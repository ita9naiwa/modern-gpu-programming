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

// Give long inline formulas a local scroll area when they become visible.
(function () {
  function mark(scope) {
    var ms = (scope instanceof Element ? scope : document).querySelectorAll('main math:not([display=block])');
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
  document.addEventListener('toggle', function (e) {
    if (e.target.matches('main details[open]')) mark(e.target);
  }, true);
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
    var byChapter = q.match(/^ch(?:apter)?\s*0?(\d{1,2})$/);
    var shown = 0;
    for (var g = 0; g < groups.length; g++) {
      var grp = groups[g], gcat = grp.getAttribute('data-ref-cat') || '';
      var cards = grp.querySelectorAll('.refentry'), gshown = 0;
      for (var i = 0; i < cards.length; i++) {
        var c = cards[i];
        var catOk = (activeCat === 'all') || (gcat === activeCat);
        var txtOk = byChapter
          ? !!c.querySelector('.ref-cited-in a[href="chapters/ch' + byChapter[1].padStart(2, '0') + '.html"]')
          : !q || (c.textContent.toLowerCase().indexOf(q) !== -1);
        var vis = catOk && txtOk;
        c.style.display = vis ? '' : 'none';
        if (vis) { gshown++; shown++; }
      }
      grp.style.display = gshown ? '' : 'none';
      var badge = grp.querySelector('.ref-group-count');
      if (badge) badge.textContent = String(gshown);
    }
    if (cnt) cnt.textContent = 'Showing ' + shown + ' of ' + allCards.length + ' sources';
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

// Local files may be treated as separate origins, so a .txt link can
// navigate away from the book even with a download attribute.
const offlineLabs = document.getElementById('offline-labs');
if (location.protocol === 'file:' && offlineLabs) {
  const sources = JSON.parse(offlineLabs.textContent);
  document.querySelectorAll('a.lab-file[download]').forEach(link => {
    const name = link.href.split('/web/listings/').pop().replace(/\.txt$/, '');
    if (sources[name]) link.href = 'data:application/octet-stream;base64,' + sources[name];
  });
}

function copyButton(container, source, label, fallback) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.setAttribute('aria-live', 'polite');
  let timer;
  button.addEventListener('click', async () => {
    clearTimeout(timer);
    try {
      await navigator.clipboard.writeText(source);
      button.textContent = 'Copied';
    } catch {
      // Local readers can disallow clipboard writes. A multi-part example
      // needs a single selectable copy even when prose separates its parts.
      const code = fallback();
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      button.textContent = 'Selected for copying';
    }
    timer = setTimeout(() => { button.textContent = label; }, 2400);
  });
  container.append(button);
}

document.querySelectorAll('details.implementation').forEach(panel => {
  const code = panel.querySelector('pre code');
  copyButton(panel.querySelector('.code-actions'), code.textContent, 'Copy code', () => code);
});

// Attach the complete, runnable program to its first block. Keep the
// individual steps next to the paragraphs that explain them.
const numpyExamples = new Map();
document.querySelectorAll('[data-numpy]').forEach(block => {
  const name = block.dataset.numpy;
  if (!numpyExamples.has(name)) numpyExamples.set(name, []);
  numpyExamples.get(name).push(block);
});
numpyExamples.forEach((blocks, name) => {
  const codes = blocks.map(block => block.querySelector('code'));
  const source = codes.map(code => code.textContent).join('\n\n') + '\n';
  const first = blocks[0].closest('.code-block') || blocks[0];
  const bar = document.createElement('div');
  bar.className = 'code-actions numpy-actions';
  const link = document.createElement('a');
  link.download = name + '.py';
  link.href = 'data:application/octet-stream;charset=utf-8,' + encodeURIComponent(source);
  link.textContent = 'Download ' + link.download;
  const badge = blocks.length > 1 ? 'NumPy · ' + blocks.length + ' steps' : 'NumPy';
  bar.append(badge, link);
  copyButton(bar, source, 'Copy example', () => {
    if (codes.length === 1) return codes[0];
    let pre = first.querySelector('pre.copy-fallback');
    if (!pre) {
      pre = document.createElement('pre');
      pre.className = 'copy-fallback';
      pre.textContent = source;
      bar.after(pre);
    }
    return pre;
  });
  first.prepend(bar);
});

// The diagrams are discrete steps. Decode just the current frame and preserve its
// authored delay. Offline readers and browsers without WebCodecs can switch
// between the native GIF and the book's printable key frames.
(function () {
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const viewers = new Map();
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) viewers.get(entry.target)(entry.isIntersecting);
  });

  document.querySelectorAll('main figure:not(.visual) > img').forEach(img => {
    const view = document.createElement('div');
    view.className = 'diagram';
    img.before(view);
    view.append(img);
    const controls = document.createElement('div');
    controls.className = 'diagram-controls';
    view.after(controls);

    function button(text, action) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = text;
      btn.addEventListener('click', action);
      controls.append(btn);
      return btn;
    }
    const zoom = button('Zoom in', () => {
      const big = view.classList.toggle('enlarged');
      zoom.textContent = big ? 'Fit width' : 'Zoom in';
      if (!big) view.scrollLeft = 0;
    });
    view.addEventListener('click', () => zoom.click());

    const gif = img.src;
    if (!gif.endsWith('.gif')) return;
    const poster = gif.replace(/\/web\/([^/]+)\.gif$/, '/figures/$1.png');
    let playing = !reduced.matches;
    let visible = false;
    let decoder, timer, duration, current = 0, count = 0;
    const toggle = button('', () => {
      playing = !playing;
      update();
    });
    const steps = document.createElement('span');
    controls.prepend(toggle, steps);

    function update() {
      clearTimeout(timer);
      if (!count) {
        toggle.textContent = playing ? 'Show still' : 'Play GIF';
        const src = playing ? gif : poster;
        if (img.src !== src) img.src = src;
        return;
      }
      toggle.textContent = playing ? 'Pause' : 'Play';
      if (playing && visible && duration) {
        timer = setTimeout(() => show(current + 1), duration);
      }
    }

    const canvas = document.createElement('canvas');
    const frame = document.createElement('span');
    let request = 0;
    async function show(index) {
      const id = ++request;
      current = (index + count) % count;
      duration = 0;
      clearTimeout(timer);
      try {
        const { image } = await decoder.decode({ frameIndex: current });
        try {
          if (id !== request) return;
          if (canvas.hidden) {
            canvas.width = image.displayWidth;
            canvas.height = image.displayHeight;
          }
          canvas.getContext('2d').drawImage(image, 0, 0);
          duration = image.duration / 1000 || 1000;
        } finally {
          image.close();
        }
        img.hidden = true;
        canvas.hidden = false;
        frame.textContent = (current + 1) + ' / ' + count;
        update();
      } catch {
        if (id === request) fallback();
      }
    }
    function fallback() {
      if (decoder) decoder.close();
      count = 0;
      canvas.remove();
      img.hidden = false;
      steps.replaceChildren();
      update();
    }
    async function init() {
      if (!window.ImageDecoder || location.protocol === 'file:') return;
      try {
        const response = await fetch(gif);
        if (!response.ok) return;
        decoder = new ImageDecoder({ data: await response.arrayBuffer(), type: 'image/gif' });
        await decoder.tracks.ready;
        count = decoder.tracks.selectedTrack.frameCount;
        if (count < 2) return fallback();
        canvas.hidden = true;
        canvas.setAttribute('role', 'img');
        canvas.setAttribute('aria-label', img.alt);
        view.append(canvas);
        function step(delta) {
          playing = false;
          show(current + delta);
        }
        const prev = button('‹', () => step(-1));
        const next = button('›', () => step(1));
        prev.setAttribute('aria-label', 'Previous frame');
        next.setAttribute('aria-label', 'Next frame');
        steps.append(prev, frame, next);
        await show(0);
      } catch {
        fallback();
      }
    }
    reduced.addEventListener('change', () => {
      playing = !reduced.matches;
      update();
    });
    update();
    let started = false;
    viewers.set(view, onScreen => {
      visible = onScreen;
      if (visible && !started) {
        started = true;
        init();
      }
      update();
    });
    observer.observe(view);
  });
})();

// Keep the question index usable offline, including with JavaScript disabled.
(function () {
  const filter = document.querySelector('.visual-filter');
  if (!filter) return;
  const search = filter.querySelector('input'), chapter = filter.querySelector('select');
  const groups = Array.from(document.querySelectorAll('.visual-group'), group => ({
    group, name: group.querySelector('h2').textContent,
    cards: Array.from(group.querySelectorAll('.visual-card'))
  }));
  function apply() {
    const words = search.value.toLowerCase().trim().split(/\s+/);
    let count = 0;
    for (const {group, name, cards} of groups) {
      let matches = 0;
      for (const card of cards) {
        const terms = [name, card.textContent, card.hash].join(' ').toLowerCase();
        card.hidden = (chapter.value && chapter.value !== group.dataset.chapter) ||
          !words.every(word => terms.includes(word));
        if (!card.hidden) matches++;
      }
      group.hidden = matches === 0;
      count += matches;
    }
    filter.querySelector('output').textContent = count === 0 ? 'No matches' : count + (count === 1 ? ' example' : ' examples');
  }
  filter.hidden = false;
  search.addEventListener('input', apply);
  chapter.addEventListener('change', apply);
  window.addEventListener('pageshow', apply);
  apply();
})();
