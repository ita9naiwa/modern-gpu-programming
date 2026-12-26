// A complete program, kept at its real line numbers while the reader follows
// one call across files. Never import or evaluate the displayed Python.
(() => {
  const guide = document.querySelector('.code-guide');
  if (!guide) return;
  const {files, steps} = JSON.parse(guide.querySelector('.guide-data').textContent);
  const offline = JSON.parse(document.querySelector('#offline-labs').textContent);
  const mount = guide.querySelector('.guide-mount');
  const dialog = document.createElement('dialog');
  dialog.className = 'reader-dialog';
  dialog.setAttribute('aria-label', 'Read the complete implementation');
  document.body.append(dialog);
  const panel = document.createElement('div');
  panel.className = 'source-panel';
  panel.innerHTML = `
    <div class="guide-controls">
      <button class="step-prev" type="button" aria-label="Previous code step">←</button>
      <select class="step-menu" aria-label="Follow the call"></select>
      <button class="step-next" type="button" aria-label="Next code step">→</button>
      <button class="reader-expand" type="button">Expand</button>
    </div>
    <div class="guide-note" aria-live="polite"><span></span> <a></a></div>
    <div class="code-bar">
      <select class="file-menu" aria-label="Source file"></select>
      <span class="row-count"></span>
      <a class="line-permalink" target="_blank" rel="noopener noreferrer"></a>
      <button class="copy-program" type="button">Copy file</button>
    </div>
    <div class="file-scroll" tabindex="0" role="region" aria-label="Python source with line numbers"><pre></pre></div>`;
  mount.append(panel);
  const get = s => panel.querySelector(s);
  const menu = get('.step-menu'), pick = get('.file-menu'), scroller = get('.file-scroll');
  const prev = get('.step-prev'), next = get('.step-next'), expand = get('.reader-expand');
  const note = get('.guide-note span'), more = get('.guide-note a');
  const lines = get('pre'), copy = get('.copy-program'), permalink = get('.line-permalink');
  const programs = new Map();
  let step = 0, requested = 0, shown, previousFocus;

  for (const [key, file] of Object.entries(files)) {
    pick.add(new Option(key + '.py' + (file.local ? '' : ' · GitHub'), key));
  }
  const short = steps[0][0] === 'fa4_simple' ? steps.findIndex(s => s[3] === 'kf-blackwell') : -1;
  function section(label, start, stop) {
    const group = document.createElement('optgroup');
    group.label = label;
    for (let i = start; i < stop; i++) {
      const [file, , , , title] = steps[i];
      const n = (i - start + 1) + ' / ' + (stop - start);
      group.append(new Option(n + '   ' + title + (files[file].local ? '' : ' · GitHub'), i));
    }
    menu.append(group);
  }
  if (short > 0) {
    section('Blackwell forward · Tensor Cores and TMEM', 0, short);
    section('Optional · Pipelined FA4, backward and comparisons', short, steps.length);
  } else {
    section('Follow the implementation', 0, steps.length);
  }

  // Local files are the same bytes used by Download. External files load
  // only on a reader action, using the pinned upstream URL in the book.
  async function program(key) {
    if (programs.has(key)) return programs.get(key);
    const file = files[key];
    let source;
    if (file.local) {
      const buf = Uint8Array.from(atob(offline[file.local]), c => c.charCodeAt(0));
      source = new TextDecoder().decode(buf);
    } else {
      const raw = file.url.replace('https://github.com/', 'https://raw.githubusercontent.com/').replace('/blob/', '/');
      const res = await fetch(raw, {credentials: 'omit', referrerPolicy: 'no-referrer', signal: AbortSignal.timeout(16000)});
      if (!res.ok) throw Error('Source unavailable');
      source = await res.text();
    }
    programs.set(key, source);
    return source;
  }

  // Treat even upstream source and comments as text. Line numbers come
  // from CSS so selecting and copying a range preserves indentation.
  const py = /(#.*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|class|in|for|while|with|if|else|elif|not|is|as|and|or|from|import|return|assert|raise|pass|break|continue|True|False|None)\b|\b\d+(?:\.\d+)?\b)/g;
  function render(source) {
    const rows = source.replace(/\r\n/g, '\n').replace(/\n$/, '').split('\n');
    const frag = document.createDocumentFragment();
    let doc = false;
    rows.forEach((str, idx) => {
      const row = document.createElement('span');
      row.className = 'code-row';
      row.dataset.n = idx + 1;
      if (doc || str.trimStart().startsWith('"""')) {
        row.textContent = str;
        row.classList.add('py-comment');
        if ((str.split('"""').length - 1) % 2) doc = !doc;
      } else {
        str.split(py).forEach((word, i) => {
          if (!word) return;
          if (!(i % 2)) { row.append(word); return; }
          const token = document.createElement('span');
          token.className = word[0] === '#' ? 'py-comment' : /^["']/.test(word) ? 'py-string' :
            /^\d/.test(word) ? 'py-number' : 'py-keyword';
          token.textContent = word;
          row.append(token);
        });
      }
      row.append('\n');
      frag.append(row);
    });
    lines.replaceChildren(frag);
    get('.row-count').textContent = rows.length.toLocaleString('en-US') + ' lines';
  }

  function focusRange(first, last) {
    for (const row of lines.querySelectorAll('.in-range')) row.classList.remove('in-range');
    const start = lines.children[first - 1];
    if (!start) return;
    for (let i = first - 1; i < Math.min(last, lines.children.length); i++) lines.children[i].classList.add('in-range');
    scroller.scrollTop = Math.max(0, start.offsetTop - 2 * start.offsetHeight);
    scroller.scrollLeft = 0;
  }

  async function choose(i, focus) {
    step = i;
    const ticket = ++requested;
    const [key, from, to, anchor, , explanation] = steps[i];
    const first = focus?.first || from, last = focus?.last || to;
    const file = files[key];
    menu.value = i; pick.value = key;
    prev.disabled = i === 0; next.disabled = i === steps.length - 1;
    next.textContent = i === short - 1 ? 'Optional →' : '→';
    note.textContent = explanation;
    more.textContent = 'Read the reasoning ↓';
    more.href = '#' + anchor;
    permalink.href = file.url + '#L' + first + (first === last ? '' : '-L' + last);
    permalink.textContent = 'L' + first + (first === last ? '' : '–' + last) + ' ↗';
    copy.disabled = true;
    copy.textContent = 'Copy file';
    if (shown !== key) {
      lines.textContent = 'Loading ' + key + '.py…';
      get('.row-count').textContent = '';
      shown = null;
    }
    try {
      const source = await program(key);
      if (ticket !== requested) return;
      if (shown !== key) render(source);
      shown = key;
      focusRange(first, last);
      copy.disabled = false;
    } catch (_) {
      if (ticket !== requested) return;
      const link = permalink.cloneNode(false);
      link.textContent = 'Open these lines on GitHub ↗';
      const retry = document.createElement('button');
      retry.textContent = 'Retry';
      retry.onclick = () => choose(i, focus);
      lines.replaceChildren('The upstream file needs an internet connection.\n', link, '   ', retry);
    }
  }

  function open() {
    if (dialog.open) return;
    previousFocus = document.activeElement;
    const position = scroller.scrollTop;
    dialog.append(panel);
    dialog.showModal();
    expand.textContent = 'Close ×';
    expand.focus({preventScroll: true});
    scroller.scrollTop = position;
  }
  dialog.onclose = () => {
    const position = scroller.scrollTop;
    mount.append(panel);
    scroller.scrollTop = position;
    expand.textContent = 'Expand';
    previousFocus?.focus({preventScroll: true});
  };
  more.onclick = () => { if (dialog.open) dialog.close(); };
  expand.onclick = () => dialog.open ? dialog.close() : open();
  menu.onchange = () => choose(Number(menu.value));
  pick.onchange = () => choose(steps.findIndex(s => s[0] === pick.value));
  prev.onclick = () => choose(step - 1);
  next.onclick = () => choose(step + 1);
  copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(programs.get(shown));
      copy.textContent = 'Copied';
    } catch (_) {
      const range = document.createRange();
      range.selectNodeContents(lines);
      const sel = window.getSelection();
      sel.removeAllRanges(); sel.addRange(range);
      copy.textContent = 'Selection ready';
    }
  };
  // A prose link goes directly to the exact line in the complete file.
  // Modified clicks and script-free readers keep the original permalink.
  document.querySelectorAll('main.book a[href*=".py#L"]').forEach(a => {
    if (guide.contains(a)) return;
    const key = Object.keys(files).find(k => a.href.split('#')[0] === files[k].url);
    const loc = a.hash.match(/^#L(\d+)(?:-L(\d+))?$/);
    if (!key || !loc) return;
    const first = Number(loc[1]), last = Number(loc[2] || loc[1]);
    const distance = s => s[0] === key ? Math.max(0, s[1] - first, first - s[2]) : Infinity;
    const i = steps.reduce((best, s, j) => distance(s) < distance(steps[best]) ? j : best, 0);
    a.classList.add('read-line');
    a.title = key + '.py · ' + a.hash.slice(1) + ' · ' + (files[key].local ? 'Read in this chapter' : 'Read from GitHub');
    a.onclick = e => {
      if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button) return;
      e.preventDefault();
      open();
      choose(i, {first, last});
    };
  });
  // Keep the longer FA4 implementation one click away from the short path.
  // In the script-free page all sections remain expanded.
  const extra = document.getElementById('kf-blackwell');
  if (extra) {
    const details = document.createElement('details');
    details.className = 'advanced-fa4';
    const summary = document.createElement('summary');
    summary.textContent = 'Optional · Open the optimized FA4 implementation and backward pass';
    details.append(summary);
    extra.before(details);
    while (details.nextSibling) details.append(details.nextSibling);
    const reveal = hash => {
      if (hash && details.contains(document.getElementById(hash.slice(1)))) details.open = true;
    };
    reveal(location.hash);
    window.addEventListener('hashchange', () => reveal(location.hash));
    document.addEventListener('click', e => {
      const a = e.target.closest('a[href^="#"]');
      if (a) reveal(a.hash);
    }, true);
  }
  choose(0);
})();
