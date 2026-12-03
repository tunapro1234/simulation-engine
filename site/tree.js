// Home tree as a canvas (Tuna, 2 Dec; CONTRACT, Home): drag to pan, wheel or pinch to zoom around the pointer,
// + / − / fit buttons, a dot grid that moves with the tree. Opens at a readable zoom; a folded sweep opens its list. Only the SVG viewBox changes; nodes stay links.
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
    place();
  }

  // Folded sweeps: a click on the stacked box opens its list next to it; a click elsewhere or Escape closes it.
  var open = null;  // [link, list]
  function place() {
    if (!open) return;
    var r = rect(), b = open[0].querySelector("rect:not(.under)").getBoundingClientRect(), list = open[1];
    var left = Math.min(b.left - r.left, r.width - list.offsetWidth - 8);
    var top = b.bottom - r.top + 8;
    if (top + list.offsetHeight > r.height - 8) top = Math.max(8, r.height - 8 - list.offsetHeight);
    list.style.left = Math.max(8, left) + "px";
    list.style.top = top + "px";
  }
  function close() { if (open) open[1].classList.remove("on"); open = null; }
  box.querySelectorAll(".fold-list").forEach(function (list) { box.appendChild(list); });  // over the canvas
  box.addEventListener("click", function (e) {
    var link = e.target.closest("a[data-fold]");
    if (link) {
      e.preventDefault();
      var list = document.getElementById(link.dataset.fold), same = open && open[1] === list;
      close();
      if (!same) { open = [link, list]; list.classList.add("on"); place(); }
    } else if (!e.target.closest(".fold-list")) close();
  });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") close(); });
  function fit() {
    var r = rect();
    view.s = Math.min((r.width - 2 * PAD) / tree.w, (r.height - 2 * PAD) / tree.h, 1.2);
    smallest = Math.min(0.2, view.s * 0.6);
    view.x = tree.x - (r.width / view.s - tree.w) / 2;
    view.y = tree.y - (r.height / view.s - tree.h) / 2;
    draw();
  }
  function opening() {  // readable, not fit-all (Tuna, 3 Dec): the best held box (graphs.opening_node) near the right, parents to the left
    box.style.height = "";
    var r = rect();
    if (r.width < 10 || r.height < 10) return;  // hidden or not laid out yet: the ResizeObserver calls again
    fit();
    var last = svg.querySelector(".node.start rect"), readable = r.width >= 640 ? 0.85 : 0.7;
    if (!last) {  // a plane with plans only (no held box yet): the right-most box, its parents to the left
      Array.prototype.forEach.call(svg.querySelectorAll(".node rect"), function (n) {
        var b = n.getBBox();
        if (!last || b.x + b.width > last.getBBox().x + last.getBBox().width) last = n;
      });
    }
    if (view.s < readable && last) {
      var b = last.getBBox();
      view.s = readable;
      view.x = Math.max(tree.x - PAD / view.s, b.x + b.width - (r.width - 2 * PAD) / view.s);
      view.y = b.y + b.height / 2 - r.height / 2 / view.s;
    }
    var need = tree.h * view.s + 2 * PAD;
    if (need < r.height) {  // the tree is shorter than the canvas: a shorter canvas, no empty dotted band (iPhone, 3 Dec)
      box.style.height = Math.max(360, Math.ceil(need)) + "px";
      r = rect();
      view.y = tree.y - (r.height / view.s - tree.h) / 2;
    } else {  // taller: the start box in view, but never scrolled past the tree's top or bottom
      view.y = Math.min(Math.max(view.y, tree.y - PAD / view.s), tree.y + tree.h + PAD / view.s - r.height / view.s);
    }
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
    if (e.button !== 0 || e.target.closest(".zoom, .fold-list")) return;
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
    if (e.target.closest(".fold-list")) return;  // the list scrolls
    e.preventDefault();
    var p = local(e), step = e.deltaMode ? e.deltaY * 33 : e.deltaY;
    zoom(Math.exp(-step * (e.ctrlKey ? 0.01 : 0.002)), p.x, p.y);  // ctrlKey: a trackpad pinch
  }, { passive: false });

  // Starts fitted (phones: readable, root in view); on resize again until the reader has moved it.
  opening();
  function again() { if (touched) draw(); else opening(); }
  new ResizeObserver(again).observe(box);
  window.addEventListener("orientationchange", function () { setTimeout(again, 300); });  // iOS settles late
  window.addEventListener("pageshow", function (e) { if (e.persisted) again(); });  // back from Safari's page cache
})();
