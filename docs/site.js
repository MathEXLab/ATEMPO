/* ATEMPO project page. No dependencies. The tables below are copied from the paper. */
(function () {
  "use strict";
  var SITE = window.SITE || {};
  var NS = "http://www.w3.org/2000/svg";
  var $ = function (id) { return document.getElementById(id); };

  function h(tag, attrs, text) {
    var e = document.createElement(tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function s(tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    return e;
  }
  function clear(e) { while (e.firstChild) e.removeChild(e.firstChild); }
  function segmented(box, options, initial, onChange) {
    var current = initial;
    options.forEach(function (o) {
      var b = h("button", { type: "button", "aria-pressed": String(o.value === initial) }, o.label);
      b.addEventListener("click", function () {
        current = o.value;
        Array.prototype.forEach.call(box.children, function (c) { c.setAttribute("aria-pressed", String(c === b)); });
        onChange(current);
      });
      box.appendChild(b);
    });
  }
  /* pointer x in viewBox units */
  function svgX(svg, evt, vbWidth) {
    var r = svg.getBoundingClientRect();
    return (evt.clientX - r.left) / r.width * vbWidth;
  }
  function placeTip(tip, wrap, evt) {
    tip.hidden = false;
    var r = wrap.getBoundingClientRect();
    var x = evt.clientX - r.left + wrap.scrollLeft + 14;
    var max = wrap.scrollLeft + r.width - tip.offsetWidth - 4;
    if (x > max) x = evt.clientX - r.left + wrap.scrollLeft - tip.offsetWidth - 14;
    tip.style.left = Math.max(wrap.scrollLeft + 4, x) + "px";
    tip.style.top = "8px";
  }

  /* ---------------------------------------------------------------- header */
  (function header() {
    $("venue").textContent = SITE.venue || "";
    var a = $("authors");
    (SITE.authors || []).forEach(function (p, i) {
      if (i) a.appendChild(document.createTextNode(", "));
      a.appendChild(p.url ? h("a", { href: p.url }, p.name) : document.createTextNode(p.name));
      if (p.aff && p.aff.length) a.appendChild(h("sup", {}, p.aff.join(",")));
    });
    var affs = SITE.affiliations || [], af = $("affil");
    affs.forEach(function (name, i) {
      var line = h("span", { class: "affline" });
      if (affs.length > 1) line.appendChild(h("sup", {}, String(i + 1)));
      line.appendChild(document.createTextNode(name));
      af.appendChild(line);
    });

    var cta = $("cta");
    function button(label, url) {
      if (url) return cta.appendChild(h("a", { class: "btn", href: url }, label));
      var b = h("span", { class: "btn off", "aria-disabled": "true" }, label + " ");
      b.appendChild(h("small", {}, "(coming soon)"));
      cta.appendChild(b);
    }
    button("Paper", SITE.paperUrl);
    button("Code", SITE.codeUrl);
    button("Video", SITE.youtubeId ? "#video" : "");
    if (SITE.bibtex) button("Cite", "#cite");
    $("readmeLink").href = SITE.codeUrl ? SITE.codeUrl + "#readme" : "#";

    /* accept a bare video id or any YouTube link (youtu.be/ID, watch?v=ID, embed/ID, shorts/ID) */
    var ytMatch = /(?:youtu\.be\/|[?&]v=|\/embed\/|\/shorts\/)([\w-]{6,})/.exec(SITE.youtubeId || "");
    var ytId = ytMatch ? ytMatch[1] : (SITE.youtubeId || "").trim();
    var v = $("videoBox");
    if (SITE.youtubeId) {
      v.appendChild(h("iframe", {
        src: "https://www.youtube-nocookie.com/embed/" + encodeURIComponent(ytId),
        title: "ATEMPO video", loading: "lazy", allowfullscreen: "",
        allow: "accelerometer; encrypted-media; gyroscope; picture-in-picture; web-share"
      }));
    } else {
      v.appendChild(h("div", { class: "ph" }, "Video coming soon"));
    }

    if (SITE.bibtex) {
      $("cite").hidden = false;
      $("bibtex").textContent = SITE.bibtex;
      $("copyBib").addEventListener("click", function () {
        var btn = this;
        navigator.clipboard.writeText(SITE.bibtex).then(function () {
          btn.textContent = "Copied";
          setTimeout(function () { btn.textContent = "Copy"; }, 1500);
        });
      });
    }
  })();

  /* ----------------------------------------------------------- mask widget */
  (function maskWidget() {
    var K = 6, L = 3, sel = { k: 3, l: 2 };
    var grid = $("klgrid");

    function maskRow(box, k, l) {
      clear(box);
      function cell(cls, name, val) {
        var c = h("div", { class: "mc " + cls });
        var v = h("span", { class: "var" }); v.innerHTML = name;      /* constant markup built below, no user input */
        c.appendChild(v);
        c.appendChild(h("b", {}, val));
        box.appendChild(c);
      }
      cell("target", "<i>y</i><sub><i>t</i></sub>", "1");
      for (var j = 1; j <= K; j++) cell((j <= k ? "cond" : "held") + (j === 1 ? " gap" : ""), "<i>x</i><sub><i>t</i>−" + j + "</sub>", j <= k ? "0" : "−1");
      for (var i = 1; i <= L; i++) cell((i <= l ? "cond" : "held") + (i === 1 ? " gap" : ""), "<i>y</i><sub><i>t</i>−" + i + "</sub>", i <= l ? "0" : "−1");
    }
    function render() {
      Array.prototype.forEach.call(grid.querySelectorAll(".kl-cell"), function (c) {
        var on = +c.dataset.k === sel.k && +c.dataset.l === sel.l;
        c.setAttribute("aria-selected", String(on));
        c.tabIndex = on ? 0 : -1;
      });
      var mA = "<b>m</b>(" + sel.k + ", " + sel.l + ")", mB = "<b>m</b>(0, " + sel.l + ")";
      var eps = function (m) { return "<i>ε</i><span class=\"supsub\"><sup>" + m + "</sup><sub><i>θ</i></sub></span>"; };
      $("maskAlab").innerHTML = "Pass 1, with the source: &nbsp;" + mA;
      $("maskBlab").innerHTML = "Pass 2, source withheld: &nbsp;" + mB;
      maskRow($("maskA"), sel.k, sel.l);
      maskRow($("maskB"), 0, sel.l);
      $("formula").innerHTML = "TE(" + sel.k + ", " + sel.l + ", <i>t</i>) = <span class=\"frac\"><i>Z</i>/2</span> · 𝔼 ‖ " +
        eps(mA) + " − " + eps(mB) + " ‖<sup>2</sup>";
      $("fitcount").textContent = "Same weights for every cell and every position t. Covering this " + K + "×" + L +
        " grid takes 1 ATEMPO fit; an estimator that fixes (k, l) before training needs " + (K * L) + ".";
    }
    for (var l = L; l >= 1; l--) {
      grid.appendChild(h("div", { class: "hdr" }, String(l)));
      for (var k = 1; k <= K; k++) {
        var c = h("button", { type: "button", class: "kl-cell", role: "gridcell", "data-k": k, "data-l": l,
          "aria-label": "k = " + k + ", l = " + l });
        c.addEventListener("click", function () { sel = { k: +this.dataset.k, l: +this.dataset.l }; render(); });
        grid.appendChild(c);
      }
    }
    grid.appendChild(h("div", { class: "hdr" }, ""));
    for (var kk = 1; kk <= K; kk++) grid.appendChild(h("div", { class: "hdr" }, String(kk)));
    grid.addEventListener("keydown", function (e) {
      var d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (!d) return;
      e.preventDefault();
      sel = { k: Math.min(K, Math.max(1, sel.k + d[0])), l: Math.min(L, Math.max(1, sel.l + d[1])) };
      render();
      grid.querySelector('[aria-selected="true"]').focus();
    });
    render();
  })();

  /* ------------------------------------------------------ moving-lag chart */
  (function movingLag() {
    var WIN = [125, 250, 500, 1000];
    /* Paper Tables 3 and 9. det = lag detection accuracy per system (switch, switch_sq, switch_sq_wk) at each window
       length; mse = forecast MSE / oracle, mean over the three systems. "once" = fitted once on the whole recording. */
    function M3(a, b, c) { return [0, 1, 2, 3].map(function (i) { return [a[i], b[i], c[i]]; }); }
    var METHODS = [
      { n: "NPEET",  sys: M3([0.67, 0.84, 0.94, 1.00], [0.95, 1.00, 1.00, 1.00], [0.42, 0.69, 0.81, 0.75]), mse: [1.83, 1.09, 1.05, 1.01], onceDet: 0.50, onceMse: 4.50 },
      { n: "NJEE",   sys: M3([0.19, 0.25, 0.69, 0.88], [0.69, 0.88, 1.00, 1.00], [0.17, 0.19, 0.19, 0.75]), mse: [2.80, 1.83, 1.17, 1.09], onceDet: 0.50, onceMse: 4.00 },
      { n: "MINE",   sys: M3([0.22, 0.41, 0.69, 1.00], [0.61, 0.94, 0.94, 1.00], [0.12, 0.22, 0.38, 0.75]), mse: [3.87, 1.28, 1.17, 1.02], onceDet: 0.50, onceMse: 4.01 },
      { n: "CCMI",   sys: M3([0.03, 0.03, 0.06, 0.88], [0.44, 0.88, 1.00, 1.00], [0.09, 0.34, 0.56, 0.88]), mse: [4.70, 2.10, 1.16, 1.00], onceDet: 0.50, onceMse: 4.00 },
      { n: "PCMI",   sys: M3([0.33, 0.44, 0.69, 0.88], [0.39, 0.81, 1.00, 1.00], [0.16, 0.19, 0.31, 0.38]), mse: [4.98, 2.21, 1.21, 1.08], onceDet: 0.50, onceMse: 4.00 },
      { n: "Liang-Kleeman", sys: M3([0.39, 0.38, 0.44, 0.38], [0.17, 0.19, 0.12, 0.12], [0.14, 0.03, 0.12, 0.25]), mse: [5.69, 5.68, 5.64, 5.70], onceDet: 0.17, onceMse: 5.71 },
      { n: "DTW",    sys: M3([0.48, 0.53, 0.75, 0.62], [0.62, 0.72, 1.00, 1.00], [0.19, 0.19, 0.44, 0.50]), mse: [2.90, 3.35, 1.11, 1.13], onceDet: 0.50, onceMse: 4.49 },
      { n: "TENDE",  sys: M3([0.06, 0.06, 0.25, 1.00], [0.14, 0.16, 0.75, 1.00], [0.12, 0.12, 0.06, 0.62]), mse: [5.73, 5.90, 2.10, 1.07], onceDet: 0.50, onceMse: 4.01 },
      { n: "ATEMPO, no time input", sys: M3([0.09, 0.03, 0.62, 1.00], [0.09, 0.25, 0.94, 1.00], [0.00, 0.09, 0.31, 1.00]), mse: [5.73, 5.72, 1.91, 1.00],
        onceSys: M3([0.59, 0.56, 0.50, 0.50], [0.55, 0.50, 0.50, 0.50], [0.78, 0.75, 0.81, 0.75]), onceMseW: [3.96, 4.01, 4.00, 4.01] }
    ];
    /* "Best baseline" as in the paper's Figure 3: per window length, for the refit and the fit-once arm. */
    var BEST = { refit: ["NPEET", "NPEET", "NPEET", "CCMI"], onceDet: "TENDE", onceMse: "CCMI" };
    /* Means as printed in Table 3 (averaged before rounding); the per-system values above give the whiskers. */
    var DET = { "NPEET": [0.68, 0.84, 0.92, 0.92], "NJEE": [0.35, 0.44, 0.62, 0.88], "MINE": [0.32, 0.52, 0.67, 0.92],
      "CCMI": [0.19, 0.42, 0.54, 0.92], "PCMI": [0.29, 0.48, 0.67, 0.75], "Liang-Kleeman": [0.23, 0.20, 0.23, 0.25],
      "DTW": [0.43, 0.48, 0.73, 0.71], "TENDE": [0.11, 0.11, 0.35, 0.88], "ATEMPO, no time input": [0.06, 0.12, 0.62, 1.00] };
    var byName = {}; METHODS.forEach(function (m) { byName[m.n] = m; m.det = DET[m.n]; if (m.onceSys) m.onceDetW = [0.64, 0.60, 0.60, 0.58]; });
    function mean(a) { return a.reduce(function (x, y) { return x + y; }, 0) / a.length; }
    function sd(a) { var m = mean(a); return Math.sqrt(a.reduce(function (x, y) { return x + (y - m) * (y - m); }, 0) / (a.length - 1)); }

    var state = { metric: "det", cmp: "best" };
    var svg = $("winSvg"), tip = $("winTip"), wrap = $("winWrap");
    var W = 900, H = 380, M = { l: 58, r: 14, t: 34, b: 46 };
    var pw = W - M.l - M.r, ph = H - M.t - M.b, gw = pw / 4, bw = gw * 0.24, gap = 4;

    segmented($("segMetric"), [{ label: "Lag detection accuracy", value: "det" }, { label: "Forecast error vs oracle", value: "mse" }],
      "det", function (v) { state.metric = v; draw(); });
    var chips = $("methodChips");
    [{ n: "best", label: "Best baseline" }].concat(METHODS.map(function (m) { return { n: m.n, label: m.n }; })).forEach(function (o) {
      var b = h("button", { type: "button", "aria-pressed": String(o.n === state.cmp) }, o.label);
      b.addEventListener("click", function () {
        state.cmp = o.n;
        Array.prototype.forEach.call(chips.children, function (c) { c.setAttribute("aria-pressed", String(c === b)); });
        draw();
      });
      chips.appendChild(b);
    });

    /* the three bars of window i: [{cls, name, v, sd}] */
    function group(i) {
      var det = state.metric === "det";
      var rn = state.cmp === "best" ? BEST.refit[i] : state.cmp;
      var on = state.cmp === "best" ? (det ? BEST.onceDet : BEST.onceMse) : state.cmp;
      var r = byName[rn], o = byName[on], once;
      if (o.onceSys) once = det ? { v: o.onceDetW[i], sd: sd(o.onceSys[i]) } : { v: o.onceMseW[i] };
      else once = det ? { v: o.onceDet, sd: 0 } : { v: o.onceMse };
      return [
        { cls: "refit", name: rn, v: det ? r.det[i] : r.mse[i], sd: det ? sd(r.sys[i]) : null },
        { cls: "once", name: on, v: once.v, sd: det ? once.sd : null },
        { cls: "atempo", name: "ATEMPO", v: 1, sd: det ? 0 : null }
      ];
    }

    var groups = [];
    function draw() {
      clear(svg); tip.hidden = true;
      var det = state.metric === "det", hi = det ? 1.12 : 6.4;
      var Y = function (v) { return M.t + ph - Math.min(v, hi) / hi * ph; };
      (det ? [0, 0.25, 0.5, 0.75, 1] : [0, 1, 2, 3, 4, 5, 6]).forEach(function (v) {
        svg.appendChild(s("line", { class: "gridline", x1: M.l, x2: M.l + pw, y1: Y(v), y2: Y(v) }));
        svg.appendChild(s("text", { x: M.l - 8, y: Y(v) + 4, "text-anchor": "end" }, det ? v.toFixed(2) : v + "×"));
      });
      svg.appendChild(s("text", { x: M.l, y: 14, class: "strong" },
        det ? "Fraction of windows whose top-ranked lag is the true lag (higher is better)"
            : "Forecast MSE relative to an oracle told the true lag (lower is better; 1× is the oracle)"));
      svg.appendChild(s("text", { x: M.l + pw / 2, y: H - 6, "text-anchor": "middle" }, "samples per window"));

      groups = WIN.map(function (w, i) { return group(i); });
      groups.forEach(function (g, i) {
        var x0 = M.l + gw * i + (gw - 3 * bw - 2 * gap) / 2;
        svg.appendChild(s("rect", { class: "hit", "data-i": i, x: M.l + gw * i, y: M.t, width: gw, height: ph, fill: "transparent" }));
        g.forEach(function (b, j) {
          var x = x0 + j * (bw + gap), top = Y(b.v), base = M.t + ph, r = 4;
          /* rounded at the data end only, square on the baseline */
          var hh = Math.max(base - top, 0.01), rr = Math.min(r, hh);
          svg.appendChild(s("path", { class: "gbar " + b.cls, d: "M" + x + " " + base + " V" + (top + rr) + " Q" + x + " " + top + " " + (x + rr) + " " + top +
            " H" + (x + bw - rr) + " Q" + (x + bw) + " " + top + " " + (x + bw) + " " + (top + rr) + " V" + base + " Z" }));
          if (b.sd) {
            var cx = x + bw / 2, a = Y(b.v + b.sd), z = Y(Math.max(0, b.v - b.sd));
            svg.appendChild(s("path", { class: "err", d: "M" + cx + " " + a + " V" + z + " M" + (cx - 5) + " " + a + " H" + (cx + 5) + " M" + (cx - 5) + " " + z + " H" + (cx + 5) }));
          }
          if (b.cls !== "atempo" && hh > 60) {          /* method name inside the bar, as in the paper figure */
            var t = s("text", { class: "inbar " + b.cls, transform: "translate(" + (x + bw / 2 + 4) + " " + (base - 8) + ") rotate(-90)" }, b.name);
            svg.appendChild(t);
          }
          if (!det) svg.appendChild(s("text", { x: x + bw / 2, y: top - 6, "text-anchor": "middle", class: b.cls === "atempo" ? "strong" : "" }, b.v.toFixed(2) + "×"));
        });
        if (det) {
          var gain = Math.round((1 - g[0].v) * 100);
          svg.appendChild(s("text", { x: x0 + 2 * (bw + gap) + bw / 2, y: Y(1) - 8, "text-anchor": "middle", class: "strong big" }, (gain > 0 ? "+" : "") + gain + "%"));
        }
        svg.appendChild(s("text", { x: M.l + gw * (i + 0.5), y: H - M.b + 18, "text-anchor": "middle" }, String(WIN[i])));
      });

      var name = state.cmp === "best" ? "Best baseline" : state.cmp;
      var lg = $("winLegend"); clear(lg);
      [["refit", name + ", refit in every window"], ["once", name + ", one fit on the whole recording"], ["atempo", "ATEMPO, one fit on the whole recording"]]
        .forEach(function (e) { var sp = h("span", {}); sp.appendChild(h("i", { class: "sw sw-" + e[0] })); sp.appendChild(document.createTextNode(e[1])); lg.appendChild(sp); });
      $("winNote").textContent = (det
        ? "Bars are the mean over the three time-varying systems and whiskers the standard deviation across them. The label above each ATEMPO bar is its margin over the refitted baseline, in percentage points. "
        : "Bars are the mean over the three time-varying systems. ") +
        (state.cmp === "best" ? "“Best baseline” picks the strongest of the eight baselines at each window length, as in the figure above." : "");
    }

    function hover(evt) {
      var i = Math.floor((svgX(svg, evt, W) - M.l) / gw);
      if (i < 0 || i > 3) { tip.hidden = true; return; }
      var det = state.metric === "det";
      clear(tip);
      tip.appendChild(h("div", { class: "t" }, WIN[i] + " samples per window"));
      var kind = { refit: "refit per window", once: "one fit", atempo: "one fit" };
      groups[i].forEach(function (b) {
        var r = h("div", { class: "r" + (b.cls === "atempo" ? " on" : "") });
        var nm = h("span", {}); nm.appendChild(h("i", { class: "k sw-" + b.cls })); nm.appendChild(document.createTextNode(b.name + ", " + kind[b.cls]));
        r.appendChild(nm);
        r.appendChild(h("span", {}, det ? b.v.toFixed(2) + (b.sd ? " ± " + b.sd.toFixed(2) : "") : b.v.toFixed(2) + "×"));
        tip.appendChild(r);
      });
      placeTip(tip, wrap, evt);
    }
    svg.addEventListener("pointermove", hover);
    svg.addEventListener("pointerdown", hover);
    svg.addEventListener("pointerleave", function () { tip.hidden = true; });

    /* table view */
    (function table() {
      var t = $("winTable"), head = h("thead"), body = h("tbody");
      var g = h("tr", { class: "grp" });
      g.appendChild(h("th", {}, ""));
      g.appendChild(h("th", { colspan: 4 }, "lag detection accuracy ↑"));
      g.appendChild(h("th", { colspan: 4 }, "forecast MSE / oracle ↓"));
      var r = h("tr"); r.appendChild(h("th", {}, "samples per window"));
      WIN.concat(WIN).forEach(function (w) { r.appendChild(h("th", {}, String(w))); });
      head.appendChild(g); head.appendChild(r);
      function row(name, det, mse, cls) {
        var tr = h("tr", cls ? { class: cls } : {});
        tr.appendChild(h("td", {}, name));
        det.concat(mse).forEach(function (v) { tr.appendChild(h("td", {}, v.toFixed(2))); });
        body.appendChild(tr);
      }
      function sub(text) { var tr = h("tr", { class: "sub" }); tr.appendChild(h("td", { colspan: 9 }, text)); body.appendChild(tr); }
      function four(v) { return [v, v, v, v]; }
      sub("refitted in every window");
      METHODS.forEach(function (m) { row(m.n, m.det, m.mse); });
      sub("fitted once on the whole recording");
      METHODS.forEach(function (m) { row(m.n, m.onceDetW || four(m.onceDet), m.onceMseW || four(m.onceMse)); });
      row("ATEMPO", four(1), four(1), "ours");
      t.appendChild(head); t.appendChild(body);
    })();
    draw();
  })();

  /* --------------------------------------------------------- result tables */
  (function tables() {
    function build(id, groups, cols, rows) {
      var t = $(id), head = h("thead"), body = h("tbody");
      if (groups) {
        var g = h("tr", { class: "grp" });
        groups.forEach(function (x) { g.appendChild(h("th", { colspan: x[1] }, x[0])); });
        head.appendChild(g);
      }
      var r = h("tr"); cols.forEach(function (c) { r.appendChild(h("th", {}, c)); }); head.appendChild(r);
      rows.forEach(function (row) {
        if (typeof row === "string") {
          var st = h("tr", { class: "sub" }); st.appendChild(h("td", { colspan: cols.length }, row)); body.appendChild(st); return;
        }
        var tr = h("tr", row[0] === "ATEMPO" ? { class: "ours" } : {});
        row.forEach(function (c) {
          var best = typeof c === "string" && c.charAt(0) === "*";
          tr.appendChild(h("td", best ? { class: "best" } : {}, best ? c.slice(1) : c));
        });
        body.appendChild(tr);
      });
      t.appendChild(head); t.appendChild(body);
    }
    /* Paper Table 2. A leading * marks the best value in a column. */
    build("t2",
      [["", 1], ["TE error % ↓", 1], ["lag detection accuracy ↑", 2], ["lag selection: R² with 5 lags ↑", 4]],
      ["", "synthetic", "synthetic", "MMTT-Bench", "NLB velocity", "NLB decoding", "MC_Maze", "mean"],
      [
        ["Liang-Kleeman", "–", "0.46 ± 0.34", "0.00", "0.789", "0.458", "0.582", "0.610"],
        ["DTW", "–", "0.71 ± 0.42", "0.00", "0.794", "0.402", "0.554", "0.583"],
        ["NPEET", "56.0 ± 38.7", "0.91 ± 0.24", "0.33", "0.805", "0.444", "0.504", "0.584"],
        ["PCMI", "55.1 ± 22.1", "0.92 ± 0.19", "*1.00", "0.794", "0.456", "0.486", "0.579"],
        ["NJEE", "32.9 ± 13.1", "0.92 ± 0.13", "0.72", "0.809", "0.402", "0.504", "0.572"],
        ["CCMI", "24.0 ± 26.4", "0.95 ± 0.08", "0.78", "*0.813", "0.417", "0.592", "0.607"],
        ["TENDE", "16.3 ± 14.0", "0.95 ± 0.12", "0.94", "0.809", "0.432", "0.504", "0.582"],
        ["MINE", "11.9 ± 8.3", "0.97 ± 0.08", "0.83", "0.785", "0.412", "0.603", "0.600"],
        ["ATEMPO", "*8.3 ± 3.3", "*0.98 ± 0.07", "0.94", "*0.812", "*0.474", "*0.619", "*0.635"]
      ]);
    /* Paper Table 1. */
    build("t1",
      [["", 1], ["iTransformer", 2], ["DLinear", 2], ["", 1]],
      ["", "MSE ↓", "Δ vs default", "MSE ↓", "Δ vs default", "selection cost (h)"],
      [
        "all 5,672 stations",
        ["Default (most recent 48 h)", "0.5562", "–", "0.5840", "–", "0"],
        ["ATEMPO", "*0.5158", "−7.28%", "*0.5252", "−10.07%", "1.8"],
        "300 stations",
        ["Default (most recent 48 h)", "0.5223", "–", "0.5510", "–", "0"],
        ["Random", "0.5066", "−3.00%", "0.5040", "−8.53%", "0"],
        ["Liang-Kleeman", "0.5039", "−3.51%", "0.5244", "−4.83%", "0.5"],
        ["DTW", "0.5021", "−3.85%", "0.5198", "−5.66%", "0.2"],
        ["NPEET", "0.5005", "−4.16%", "0.5192", "−5.77%", "2.6"],
        ["PCMI", "0.4994", "−4.38%", "0.4979", "−9.64%", "1.3"],
        ["MINE", "0.5222", "−0.01%", "0.5147", "−6.58%", "4.6"],
        ["NJEE", "0.4971", "−4.81%", "0.4965", "−9.89%", "2.9"],
        ["CCMI", "*0.4904", "−6.10%", "*0.4917", "−10.77%", "4.4"],
        ["ATEMPO", "*0.4904", "−6.10%", "0.4948", "−10.21%", "1.8"]
      ]);
  })();
})();
