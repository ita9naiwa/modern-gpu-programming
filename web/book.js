(function () {
  const P1 = "Part I · Foundations";
  const P2 = "Part II · GEMM, CuTe & SMEM";
  const P3 = "Part III · Hopper & Blackwell";
  const P4 = "Part IV · Modern AI Kernels";
  const P5 = "Part V · Production Systems";
  const P6 = "Part VI · Python-Native GPU Programming";

  // Single source of truth for navigation. Paths are relative to the book root.
  const CHAPTERS = [
    { id: "index", num: "00", week: "Overview", title: "Overview & Contents", hours: 1, path: "index.html", part: "Start" },
    { id: "ch01", num: "01", week: "Week 1", title: "GPU Hardware, SIMT & Roofline", hours: 12, path: "chapters/ch01_gpu_hardware_roofline.html", part: P1 },
    { id: "ch02", num: "02", week: "Week 2", title: "CUDA Core Patterns: Coalescing, Shuffle, Reduce", hours: 12, path: "chapters/ch02_cuda_core_patterns.html", part: P1 },
    { id: "ch03", num: "03", week: "Week 3", title: "PTX, SASS & the Memory Model", hours: 12, path: "chapters/ch03_ptx_sass_memory_model.html", part: P1 },
    { id: "ch04", num: "04", week: "Week 4", title: "The GEMM Optimization Ladder", hours: 14, path: "chapters/ch04_gemm_optimization_ladder.html", part: P2 },
    { id: "ch05", num: "05", week: "Week 5", title: "CuTe Layout Algebra", hours: 14, path: "chapters/ch05_cute_layout_algebra.html", part: P2 },
    { id: "ch06", num: "06", week: "Week 6", title: "Shared Memory Banks & Swizzling", hours: 12, path: "chapters/ch06_smem_banks_swizzling.html", part: P2 },
    { id: "ch07", num: "07", week: "Week 7", title: "Hopper TMA, mbarrier & Pipelines", hours: 14, path: "chapters/ch07_hopper_tma_mbarrier_pipeline.html", part: P3 },
    { id: "ch08", num: "08", week: "Week 8", title: "Blackwell tcgen05, TMEM & CuTe DSL", hours: 14, path: "chapters/ch08_blackwell_tcgen05_tmem_dsl.html", part: P3 },
    { id: "ch09", num: "09", week: "Week 9", title: "FlashAttention (FA1 to FA4) & Block-Sparse Attention", hours: 14, path: "chapters/ch09_flash_attention_sparse.html", part: P4 },
    { id: "ch10", num: "10", week: "Week 10", title: "Triton, Inductor & Fusion Design", hours: 12, path: "chapters/ch10_triton_inductor_fusion.html", part: P4 },
    { id: "ch11", num: "11", week: "Week 11", title: "Profiling, Debugging & Determinism", hours: 12, path: "chapters/ch11_profiling_debugging_determinism.html", part: P5 },
    { id: "ch12", num: "12", week: "Week 12", title: "Distributed Systems & Capstone", hours: 16, path: "chapters/ch12_distributed_systems_capstone.html", part: P5 },
    { id: "ch13", num: "13", week: "Week 13", title: "CuTe DSL in Python", hours: 14, path: "chapters/ch13_cute_dsl_python.html", part: P6 },
    { id: "ch14", num: "14", week: "Week 14", title: "Python-Native CUDA: cuTile, cuda.core, Helion & TileLang", hours: 14, path: "chapters/ch14_python_native_cuda_cutile.html", part: P6 },
    { id: "references", num: "R", week: "Library", title: "References (Verified Library)", hours: 0, path: "references.html", part: "Library" },
    { id: "exercises", num: "EX", week: "Workbook", title: "Exercises & Capstone Projects", hours: 0, path: "exercises.html", part: "Library" },
    { id: "cheatsheet", num: "CS", week: "Cheat Sheet", title: "Must-Remember Cheat Sheet", hours: 0, path: "cheatsheet.html", part: "Library" }
  ];

  const EXERCISE_IDS = [];
  for (let i = 1; i <= 14; i++) EXERCISE_IDS.push("ex" + String(i).padStart(2, "0"));
  for (let i = 1; i <= 3; i++) EXERCISE_IDS.push("cap" + i);

  const STORAGE_DONE = "gpu_bible_completed_v1";
  const STORAGE_THEME = "gpu_bible_theme_v1";
  const STORAGE_EX = "gpu_bible_exercises_v1";
  const STORAGE_QUIZ = "gpu_bible_quiz_v1";
  const ALL_KEYS = [STORAGE_DONE, STORAGE_EX, STORAGE_QUIZ];

  function readJSON(key) {
    try {
      const v = JSON.parse(localStorage.getItem(key) || "{}");
      return v && typeof v === "object" && !Array.isArray(v) ? v : {};
    } catch (_) {
      return {};
    }
  }

  function writeJSON(key, obj) {
    try { localStorage.setItem(key, JSON.stringify(obj)); } catch (_) {}
  }

  function emitProgress(kind, detail) {
    try {
      document.dispatchEvent(new CustomEvent("gpubible:progress", { detail: Object.assign({ kind }, detail || {}) }));
    } catch (_) {}
  }

  function getCompleted() { return readJSON(STORAGE_DONE); }
  function setCompleted(obj) {
    writeJSON(STORAGE_DONE, obj);
    emitProgress("chapter");
  }

  function getExerciseDone() { return readJSON(STORAGE_EX); }
  function setExerciseDone(id, value) {
    if (EXERCISE_IDS.indexOf(id) < 0) return false;
    const cur = getExerciseDone();
    if (value) cur[id] = true; else delete cur[id];
    writeJSON(STORAGE_EX, cur);
    emitProgress("exercise", { id, done: Boolean(value) });
    return true;
  }

  // Stored shape: { pageId: { total, first: { "<quizIndex>": true|false } } } (first answer only).
  function recordQuizAnswer(pageId, index, total, correct) {
    const all = readJSON(STORAGE_QUIZ);
    const saved = all[pageId];
    const rec = saved && typeof saved === "object" && !Array.isArray(saved) ? saved : { total: 0 };
    if (!rec.first || typeof rec.first !== "object" || Array.isArray(rec.first)) rec.first = {};
    rec.total = total;
    if (!(String(index) in rec.first)) {
      rec.first[String(index)] = Boolean(correct);
      all[pageId] = rec;
      writeJSON(STORAGE_QUIZ, all);
      emitProgress("quiz", { id: pageId });
    }
  }

  // Returns { byPage: { id: {correct, answered, total} }, correct, answered, total }.
  function getQuizScore() {
    const all = readJSON(STORAGE_QUIZ);
    const out = { byPage: {}, correct: 0, answered: 0, total: 0 };
    Object.keys(all).forEach((id) => {
      const rec = all[id] || {};
      const first = rec.first && typeof rec.first === "object" && !Array.isArray(rec.first) ? rec.first : {};
      const keys = Object.keys(first).filter((k) => /^\d+$/.test(k) && typeof first[k] === "boolean");
      const c = keys.filter((k) => first[k]).length;
      const s = { correct: c, answered: keys.length, total: Math.max(Number.isFinite(rec.total) ? rec.total : 0, keys.length) };
      out.byPage[id] = s;
      out.correct += s.correct;
      out.answered += s.answered;
      out.total += s.total;
    });
    return out;
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    try { localStorage.setItem(STORAGE_THEME, theme); } catch (_) {}
    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.textContent = theme === "light" ? "Dark" : "Light";
    });
  }

  function initTheme() {
    document.documentElement.setAttribute("data-theme", "light");
  }

  // Root pages (index/references/exercises) link directly; chapter pages live one level down.
  function isSubdirPage(currentId) {
    const entry = CHAPTERS.find((c) => c.id === currentId);
    if (entry) return entry.path.indexOf("/") >= 0;
    return /\/chapters\/[^/]*$/.test(String(location.pathname).replace(/\\/g, "/"));
  }

  function resolveHref(targetPath, isSubdir) {
    return isSubdir ? "../" + targetPath : targetPath;
  }

  function closeDrawer() {
    const sidebar = document.getElementById("book-sidebar");
    if (sidebar) sidebar.classList.remove("open");
    const btn = document.getElementById("mobile-menu-btn");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function paintDoneDots() {
    const done = getCompleted();
    const toggleBtn = document.getElementById("toggle-complete-btn");
    if (toggleBtn) {
      const isDone = Boolean(done[document.body.getAttribute("data-chapter")]);
      toggleBtn.className = "lab-btn " + (isDone ? "lab-btn-primary" : "");
      toggleBtn.textContent = isDone ? "✓ Done (click to undo)" : "○ Mark this chapter as done";
    }
    document.querySelectorAll(".sidebar .nav-item a[data-nav-id]").forEach((a) => {
      const has = Boolean(done[a.getAttribute("data-nav-id")]);
      const existing = a.querySelector(".nav-done-dot");
      if (has && !existing) {
        const dot = document.createElement("span");
        dot.className = "nav-done-dot";
        dot.title = "Completed";
        a.appendChild(dot);
      } else if (!has && existing) {
        existing.remove();
      }
    });
  }

  function buildShell() {
    const currentId = document.body.getAttribute("data-chapter") || "index";
    const isSubdir = isSubdirPage(currentId);
    const done = getCompleted();

    const bar = document.createElement("div");
    bar.id = "progress-bar";
    document.body.prepend(bar);

    const topbar = document.createElement("div");
    topbar.className = "mobile-topbar";
    topbar.innerHTML = `
      <button type="button" class="icon-btn" id="mobile-menu-btn" aria-expanded="false" aria-controls="book-sidebar">Contents</button>
      <strong style="font-size:14px;">Modern GPU Programming</strong>
      <span></span>
    `;
    document.body.prepend(topbar);

    const sidebar = document.getElementById("book-sidebar");
    if (sidebar) {
      const parts = [];
      let lastPart = null;
      CHAPTERS.forEach((ch) => {
        if (ch.part !== lastPart) {
          parts.push({ name: ch.part, items: [] });
          lastPart = ch.part;
        }
        parts[parts.length - 1].items.push(ch);
      });

      let navHtml = `
        <div class="sidebar-header">
          <div>
            <div class="brand-kicker">GPU Systems Textbook</div>
            <div class="brand-title"><a href="${resolveHref("index.html", isSubdir)}">Modern GPU Programming</a></div>
          </div>
          <div class="sidebar-tools">
            <button type="button" class="icon-btn" id="sidebar-collapse-btn" title="Hide sidebar ([)">◀</button>
          </div>
        </div>
      `;

      parts.forEach((part) => {
        navHtml += `<div class="nav-group-label">${part.name}</div><ul class="nav-list">`;
        part.items.forEach((ch) => {
          const active = ch.id === currentId ? "active" : "";
          const dot = done[ch.id] ? `<span class="nav-done-dot" title="Completed"></span>` : "";
          navHtml += `
            <li class="nav-item">
              <a href="${resolveHref(ch.path, isSubdir)}" class="${active}" data-nav-id="${ch.id}"${active ? ' aria-current="page"' : ""}>
                <span class="nav-num">${ch.num}</span>
                <span>${ch.title}</span>
                ${dot}
              </a>
            </li>
          `;
        });
        navHtml += `</ul>`;
      });

      const h2s = Array.from(document.querySelectorAll(".chapter-container h2"));
      if (h2s.length > 0) {
        navHtml += `<div class="toc-local"><div class="nav-group-label" style="margin-top:0;">On this page</div>`;
        h2s.forEach((h, i) => {
          if (!h.id) h.id = "sec-" + (i + 1);
          navHtml += `<a href="#${h.id}" data-toc-id="${h.id}">${h.textContent.trim()}</a>`;
        });
        navHtml += `</div>`;
      }

      sidebar.innerHTML = navHtml;

      // Close the mobile drawer after any navigation click inside it.
      sidebar.addEventListener("click", (e) => {
        const a = e.target && e.target.closest ? e.target.closest("a") : null;
        if (a) closeDrawer();
      });
    }

    const menuBtn = document.getElementById("mobile-menu-btn");
    if (menuBtn && sidebar) {
      menuBtn.addEventListener("click", () => {
        const open = sidebar.classList.toggle("open");
        menuBtn.setAttribute("aria-expanded", open ? "true" : "false");
      });
    }
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

    // Desktop collapsible sidebar toggle + floating reopen button
    const STORAGE_SIDEBAR = "gpu_bible_sidebar_v1";
    const fab = document.createElement("button");
    fab.type = "button";
    fab.className = "sidebar-fab";
    fab.id = "sidebar-reopen-btn";
    fab.title = "Show sidebar ([)";
    fab.textContent = "Contents";
    document.body.appendChild(fab);

    function setSidebarCollapsed(collapsed) {
      document.body.classList.toggle("sidebar-collapsed", collapsed);
      try { localStorage.setItem(STORAGE_SIDEBAR, collapsed ? "1" : "0"); } catch (_) {}
    }

    try {
      if (localStorage.getItem(STORAGE_SIDEBAR) === "1") {
        document.body.classList.add("sidebar-collapsed");
      }
    } catch (_) {}

    const collapseBtn = document.getElementById("sidebar-collapse-btn");
    if (collapseBtn) {
      collapseBtn.addEventListener("click", () => setSidebarCollapsed(true));
    }
    fab.addEventListener("click", () => setSidebarCollapsed(false));

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "[" && !ev.metaKey && !ev.ctrlKey && !ev.altKey) {
        const tag = (ev.target && ev.target.tagName) || "";
        if (!["INPUT", "TEXTAREA", "SELECT"].includes(tag)) {
          setSidebarCollapsed(!document.body.classList.contains("sidebar-collapsed"));
        }
      }
    });

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "dark";
        applyTheme(cur === "dark" ? "light" : "dark");
      });
    });

    // Footer: completion toggle (chapters only) + prev/next pager (every page except index).
    const footerSlot = document.getElementById("chapter-footer-slot");
    const idx = CHAPTERS.findIndex((c) => c.id === currentId);
    if (footerSlot && idx > 0) {
      const prev = CHAPTERS[idx - 1];
      const next = CHAPTERS[idx + 1];
      const isChapter = /^ch\d\d$/.test(currentId);
      const isDone = Boolean(done[currentId]);
      const completeHtml = isChapter ? `
          <div class="complete-bar">
            <div>
              <strong>Chapter progress</strong>
              <div style="font-size:13px; color:var(--muted);">Saved locally in your browser.</div>
            </div>
            <button type="button" class="lab-btn ${isDone ? "lab-btn-primary" : ""}" id="toggle-complete-btn">
              ${isDone ? "✓ Done (click to undo)" : "○ Mark this chapter as done"}
            </button>
          </div>` : "";
      footerSlot.innerHTML = `
        <div class="chapter-footer">${completeHtml}
          <div class="pager">
            ${prev ? `<a href="${resolveHref(prev.path, isSubdir)}"><div class="pager-dir">← Previous</div><div class="pager-title">${prev.num}. ${prev.title}</div></a>` : ""}
            ${next ? `<a href="${resolveHref(next.path, isSubdir)}" style="text-align:right;"><div class="pager-dir">Next →</div><div class="pager-title">${next.num}. ${next.title}</div></a>` : `<a href="${resolveHref("index.html", isSubdir)}" style="text-align:right;"><div class="pager-dir">Finish →</div><div class="pager-title">Back to Overview</div></a>`}
          </div>
        </div>
      `;

      const toggleBtn = document.getElementById("toggle-complete-btn");
      if (toggleBtn) {
        toggleBtn.addEventListener("click", () => {
          const curDone = getCompleted();
          if (curDone[currentId]) delete curDone[currentId]; else curDone[currentId] = true;
          setCompleted(curDone);
          const nowDone = Boolean(curDone[currentId]);
          toggleBtn.className = "lab-btn " + (nowDone ? "lab-btn-primary" : "");
          toggleBtn.textContent = nowDone ? "✓ Done (click to undo)" : "○ Mark this chapter as done";
          paintDoneDots();
        });
      }
    }
  }

  function initScrollAndProgress() {
    const bar = document.getElementById("progress-bar");
    const tocLinks = Array.from(document.querySelectorAll(".toc-local a[data-toc-id]"));
    const headings = tocLinks.map((a) => document.getElementById(a.getAttribute("data-toc-id"))).filter(Boolean);

    function onScroll() {
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docH > 0 ? Math.min(100, Math.max(0, (window.scrollY / docH) * 100)) : 0;
      if (bar) bar.style.width = pct + "%";

      if (headings.length > 0) {
        let activeId = headings[0].id;
        for (const h of headings) {
          if (h.getBoundingClientRect().top <= 120) activeId = h.id;
        }
        tocLinks.forEach((a) => {
          a.classList.toggle("active", a.getAttribute("data-toc-id") === activeId);
        });
      }
    }
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  function initCopyButtons() {
    document.querySelectorAll(".code-block").forEach((block) => {
      const btn = block.querySelector(".copy-btn");
      const code = block.querySelector("pre code");
      if (!btn || !code) return;
      btn.addEventListener("click", () => {
        navigator.clipboard?.writeText(code.textContent).then(() => {
          const old = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => { btn.textContent = old; }, 1400);
        }).catch(() => {});
      });
    });
  }

  // Tabs pair buttons and panels by order; panels may hold any content (code, figures, labs).
  function initCodeTabs() {
    document.querySelectorAll(".code-tabs").forEach((wrap) => {
      const btns = Array.from(wrap.querySelectorAll(".tab-btn"));
      const panels = Array.from(wrap.querySelectorAll(".tab-panel"));
      function show(i) {
        btns.forEach((b, j) => {
          b.classList.toggle("active", i === j);
          b.setAttribute("aria-selected", i === j ? "true" : "false");
        });
        panels.forEach((p, j) => p.classList.toggle("active", i === j));
      }
      btns.forEach((btn, i) => btn.addEventListener("click", () => show(i)));
      let start = btns.findIndex((b) => b.classList.contains("active"));
      if (start < 0) start = panels.findIndex((p) => p.classList.contains("active"));
      if (btns.length && panels.length) show(start < 0 ? 0 : start);
    });
  }

  function initQuizzes() {
    const pageId = document.body.getAttribute("data-chapter") || "index";
    const boxes = Array.from(document.querySelectorAll(".quiz-box"));
    boxes.forEach((box, qi) => {
      const opts = Array.from(box.querySelectorAll(".quiz-opt"));
      const fb = box.querySelector(".quiz-feedback");
      opts.forEach((opt) => {
        opt.addEventListener("click", () => {
          const isCorrect = opt.getAttribute("data-correct") === "true";
          recordQuizAnswer(pageId, qi, boxes.length, isCorrect);
          opts.forEach((o) => {
            o.classList.remove("correct", "wrong");
            if (o.getAttribute("data-correct") === "true") o.classList.add("correct");
          });
          if (!isCorrect) opt.classList.add("wrong");
          if (fb) {
            const explain = opt.getAttribute("data-explain") || fb.getAttribute("data-default") || "";
            fb.innerHTML = (isCorrect ? "<strong style='color:var(--green)'>✓ Correct!</strong> " : "<strong style='color:var(--rose)'>✗ Not quite!</strong> ") + explain;
            fb.classList.add("show");
          }
        });
      });
    });
  }

  window.GPUBible = {
    CHAPTERS,
    EXERCISE_IDS,
    getCompleted,
    setCompleted,
    getExerciseDone,
    setExerciseDone,
    getQuizScore
  };

  document.addEventListener("DOMContentLoaded", () => {
    buildShell();
    initTheme();
    initScrollAndProgress();
    initCopyButtons();
    initCodeTabs();
    initQuizzes();
    // Progress changed in another tab: refresh dots and tell dashboards.
    window.addEventListener("storage", (e) => {
      if (!e.key || ALL_KEYS.indexOf(e.key) >= 0) {
        paintDoneDots();
        emitProgress("storage");
      }
    });
    document.addEventListener("gpubible:progress", paintDoneDots);
    window.addEventListener("pageshow", paintDoneDots);
  });
})();
