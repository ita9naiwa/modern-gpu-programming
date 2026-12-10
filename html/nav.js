// Collapsible Part I-VIII sidebar, mobile drawer, offline references search/filter, and cheatsheet recall.
// Plain JavaScript, zero network dependencies, works directly from file://.
(function () {
  var b = document.body, t = document.getElementById('sidebar-toggle'), s = document.getElementById('sidebar');
  if (!t) return;
  var narrow = function () { return window.matchMedia('(max-width: 1000px)').matches; };
  var backdrop = document.getElementById('sidebar-backdrop');
  function syncAria() {
    var open = narrow() ? b.classList.contains('sidebar-open') : !b.classList.contains('sidebar-collapsed');
    t.setAttribute('aria-expanded', open ? 'true' : 'false');
  }
  t.addEventListener('click', function () {
    b.classList.toggle(narrow() ? 'sidebar-open' : 'sidebar-collapsed');
    syncAria();
  });
  if (backdrop) backdrop.addEventListener('click', function () { b.classList.remove('sidebar-open'); syncAria(); });
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape' && b.classList.contains('sidebar-open')) { b.classList.remove('sidebar-open'); syncAria(); }
  });
  if (s) {
    s.addEventListener('click', function (e) {
      var a = e.target.closest ? e.target.closest('a') : null;
      if (a && a.getAttribute('href') && a.getAttribute('href').charAt(0) === '#') {
        b.classList.remove('sidebar-open');
        syncAria();
      }
    });
    // Persist collapsed Part I-VIII groups across page loads while keeping the active part open
    var KEY = 'gpuBibleCollapsedParts';
    var collapsed = {};
    try { collapsed = JSON.parse(sessionStorage.getItem(KEY) || '{}') || {}; } catch (_) {}
    var parts = s.querySelectorAll('details.part-details[data-part]');
    for (var i = 0; i < parts.length; i++) {
      (function (det) {
        var pid = det.getAttribute('data-part');
        var hasActive = det.querySelector('li.current, a.is-current-part');
        if (collapsed[pid] && !hasActive) det.open = false;
        var plink = det.querySelector('summary a.part-link');
        if (plink) {
          plink.addEventListener('click', function (ev) {
            if (plink.classList.contains('is-current-part')) {
              ev.preventDefault();
              det.open = !det.open;
            } else {
              ev.stopPropagation();
            }
          });
        }
        det.addEventListener('toggle', function () {
          try {
            if (det.open) delete collapsed[pid]; else collapsed[pid] = 1;
            sessionStorage.setItem(KEY, JSON.stringify(collapsed));
          } catch (_) {}
        });
      })(parts[i]);
    }
    var activeEl = s.querySelector('li.current, a.is-current-part, li.overview-item.current-page');
    if (activeEl && activeEl.scrollIntoView) {
      try { activeEl.scrollIntoView({ block: 'nearest' }); } catch (_) {}
    }
  }
  var curA = document.querySelector('aside.sidebar li.current > details > summary > a');
  if (curA) curA.addEventListener('click', function (e) { e.preventDefault(); var d = curA.closest('details'); d.open = !d.open; });
  syncAria();
})();

// Interactive labs are same-page iframes that size themselves: each lab page (web/*.html, with the snippet that
// scripts/build_all.py adds) posts its content height; here the matching iframe gets exactly that height, so the
// frame never has a scrollbar and the last card is never cut off.  postMessage works from file://.
(function () {
  window.addEventListener('message', function (e) {
    var d = e.data;
    if (!d || d.gpuLabHeight === undefined) return;
    var fr = document.querySelectorAll('iframe.lab-frame');
    for (var i = 0; i < fr.length; i++) {
      if (fr[i].contentWindow === e.source) { fr[i].style.height = Math.ceil(d.gpuLabHeight) + 'px'; fr[i].setAttribute('data-lab-sized', '1'); }
    }
  });
})();

// An inline formula that is wider than its line (a long worked computation on a phone) gets class "wide"
// (book.css: it scrolls inside its own box), so the page body never scrolls sideways.  Display math is left alone.
(function () {
  function mark() {
    var ms = document.querySelectorAll('main math:not([display=block])');
    for (var i = 0; i < ms.length; i++) {
      var m = ms[i];
      if (m.parentElement && m.parentElement.classList.contains('math-scroll')) {
        var sp = m.parentElement;
        sp.replaceWith(m);
      }
      var box = m.parentElement;
      while (box && getComputedStyle(box).display.indexOf('inline') === 0) box = box.parentElement;
      if (!box) continue;
      var bw = box.getBoundingClientRect(), mw = m.getBoundingClientRect();
      if (mw.width > bw.width - 1 || mw.right > bw.right + 1) {
        var wrap = document.createElement('span');
        wrap.className = 'math-scroll';
        m.replaceWith(wrap);
        wrap.appendChild(m);
      }
    }
  }
  var t = null;
  window.addEventListener('load', mark);
  window.addEventListener('resize', function () { clearTimeout(t); t = setTimeout(mark, 150); });
  if (document.readyState !== 'loading') mark(); else document.addEventListener('DOMContentLoaded', mark);
})();

// Offline instant search & topic filter on references.html (works from file://).
(function () {
  var tb = document.getElementById('ref-toolbar');
  if (!tb) return;
  var inp = tb.querySelector('.ref-search-input');
  var cnt = tb.querySelector('.ref-count');
  var chips = tb.querySelectorAll('.ref-chip');
  var groups = document.querySelectorAll('.ref-group');
  var allCards = document.querySelectorAll('.ref-group .refentry');
  var activeCat = 'all';
  function apply() {
    var q = (inp ? inp.value : '').toLowerCase().trim();
    var shown = 0;
    for (var g = 0; g < groups.length; g++) {
      var grp = groups[g], gcat = grp.getAttribute('data-ref-cat') || '';
      var cards = grp.querySelectorAll('.refentry'), gshown = 0;
      for (var i = 0; i < cards.length; i++) {
        var c = cards[i];
        var catOk = (activeCat === 'all') || (gcat === activeCat);
        var txtOk = !q || (c.textContent.toLowerCase().indexOf(q) !== -1);
        var vis = catOk && txtOk;
        c.style.display = vis ? '' : 'none';
        if (vis) { gshown++; shown++; }
      }
      grp.style.display = gshown ? '' : 'none';
      var badge = grp.querySelector('.ref-group-count');
      if (badge) badge.textContent = String(gshown);
    }
    if (cnt) cnt.textContent = 'Showing ' + shown + ' of ' + allCards.length + ' verified sources';
  }
  if (inp) inp.addEventListener('input', apply);
  for (var c = 0; c < chips.length; c++) {
    (function (btn) {
      btn.addEventListener('click', function () {
        activeCat = btn.getAttribute('data-cat') || 'all';
        for (var j = 0; j < chips.length; j++) chips[j].classList.toggle('active', chips[j] === btn);
        apply();
      });
    })(chips[c]);
  }
  // Wire chapter filter links in the reading-order table if clicked
  var chFilters = document.querySelectorAll('a[data-ref-filter]');
  for (var k = 0; k < chFilters.length; k++) {
    (function (lnk) {
      lnk.addEventListener('click', function (ev) {
        ev.preventDefault();
        activeCat = 'all';
        for (var j = 0; j < chips.length; j++) chips[j].classList.toggle('active', chips[j].getAttribute('data-cat') === 'all');
        if (inp) { inp.value = lnk.getAttribute('data-ref-filter') || ''; inp.focus(); }
        apply();
        tb.scrollIntoView({ behavior: 'smooth', block: 'start' });
      });
    })(chFilters[k]);
  }
  apply();
})();

// Cheatsheet Quiz / Hide Answers interactive recall mode (works from file://).
(function () {
  var btn = document.getElementById('cheat-quiz-toggle');
  if (!btn) return;
  btn.addEventListener('click', function () {
    var on = document.body.classList.toggle('quiz-blur');
    btn.setAttribute('aria-pressed', on ? 'true' : 'false');
    btn.textContent = on ? 'Show All Answers' : 'Quiz / Hide Answers';
    if (!on) {
      var rev = document.querySelectorAll('.revealed');
      for (var i = 0; i < rev.length; i++) rev[i].classList.remove('revealed');
    }
  });
  document.addEventListener('click', function (e) {
    if (!document.body.classList.contains('quiz-blur')) return;
    var cell = e.target.closest ? e.target.closest('main.book table td:nth-child(2), main.book div.formula') : null;
    if (cell) cell.classList.toggle('revealed');
  });
})();
