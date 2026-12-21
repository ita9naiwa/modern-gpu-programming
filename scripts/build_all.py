#!/usr/bin/env python3
"""build_all.py -- build the PDF, EPUB and HTML editions (and one chapter standalone).

  python3 scripts/build_all.py all|pdf|epub|html [--strict]
  python3 scripts/build_all.py chapter 01
  python3 scripts/build_all.py check [--src DIR]

Fatal: tool errors, undefined references, duplicate labels, missing glyphs, missing figures,
broken #links in the HTML.  A reference or link into a chapter that is still a stub
(first line "%% STUB") only warns, until --strict (used by the integration row).
Needs tectonic and pandoc on PATH or in ~/.local/bin.  No shell-escape, no network access
except the first tectonic run, which downloads its TeX bundle into ~/.cache/Tectonic.
"""
import argparse, glob, hashlib, html as htmlmod, json, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
os.environ["PATH"] = os.pathsep.join((os.path.join(ROOT, ".local", "bin"),
                                     os.path.expanduser("~/.local/bin"), os.environ.get("PATH", "")))
PDF = os.path.join(DIST, "gpu-engineering-bible.pdf")
EPUB = os.path.join(DIST, "gpu-engineering-bible.epub")
HTMLDIR = os.path.join(DIST, "html")
ERRORS, WARNINGS = [], []


def err(m):
    ERRORS.append(m)
    print("ERROR:", m, file=sys.stderr)


def warn(m):
    WARNINGS.append(m)
    print("warning:", m, file=sys.stderr)


# All editions read the same Markdown files. The numeric filename is the
# reading order, not the permanent anchor (e.g. ch02.md starts with #ch05).
READER = "markdown-smart-auto_identifiers-implicit_header_references-raw_tex-raw_html"
PRINT = os.path.join(DIST, "print")


def sources():
    return sorted(glob.glob(os.path.join(ROOT, "chapters", "ch[0-9][0-9].md"))) + [
        os.path.join(ROOT, "appendices", name + ".md")
        for name in ("cheatsheet", "references", "exercises")]


def tex_files():
    return [os.path.join(PRINT, os.path.relpath(p, ROOT)[:-3] + ".tex") for p in sources()]


def chapter_semantic_id(path):
    with open(path, encoding="utf-8") as f:
        m = re.search(r"^# .+?\{#(ch\d\d)\}\s*$", f.readline())
    if not m:
        raise ValueError("Chapter needs a stable ID in its first heading: " + path)
    return m.group(1)


def is_stub(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.readline().startswith("%% STUB")
    except OSError:
        return False


def stub_prefixes():
    """label prefixes ('ch10', 'app:references') that belong to files that are still stubs"""
    out = set()
    for p in sources():
        if is_stub(p):
            fn = os.path.basename(p)
            out.add(chapter_semantic_id(p) if re.match(r"ch\d\d\.md$", fn) else "app:" + fn[:-3])
    return out


def label_in_stub(label, stubs):
    m = re.match(r"(ch\d\d|app:[a-z]+)", label)
    return bool(m) and m.group(1) in stubs


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def figure_ids():
    ids = []
    for p in sources():
        with open(p, encoding="utf-8") as f:
            for m in re.finditer(r"\]\(figures/([\w.-]+)\.png\)", f.read()):
                ids.append((m.group(1), os.path.relpath(p, ROOT)))
    return ids


def check_figures(final):
    for fid, src in figure_ids():
        if not os.path.exists(os.path.join(ROOT, "figures", fid + ".png")):
            msg = "missing figure figures/%s.png (called in %s)" % (fid, src)
            if final:
                err(msg)
            else:
                warn(msg)


def other_chapter_labels(exclude_abs):
    out = set()
    for p in tex_files():
        if os.path.abspath(p) == os.path.abspath(exclude_abs):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                txt = re.sub(r"(?m)^\s*%.*$", "", fh.read())
            out.update(re.findall(r"\\label\{([^}]+)\}", txt))
            out.update(re.findall(r"\\(?:dualfigure|duallab)\{([^}]+)\}", txt))
        except OSError:
            pass
    return out


def scan_tex_log(log, stubs, own=None, final=True, ext_labels=None):
    """own: label prefix of the standalone chapter; labels of other chapters are not checked then"""
    for m in re.finditer(r"(?:Hyper reference|Reference) `([^']+)' on page \d+ undefined", log):
        lab = m.group(1)
        if ext_labels is not None and lab in ext_labels:
            continue
        if own is not None and not lab.startswith(own):
            continue
        if label_in_stub(lab, stubs):
            warn("reference to stub chapter: " + lab)
        else:
            err("undefined reference: " + lab)
    for m in re.finditer(r"Label `([^']+)' multiply defined", log):
        err("duplicate label: " + m.group(1))
    for m in re.finditer(r"Missing character: There is no (.*?) in font", log):
        err("missing glyph: " + m.group(1))
    for m in re.finditer(r"PENDING-FIGURE (\S+)", log):
        (err if final else warn)("figure not built yet: " + m.group(1))
    for m in re.finditer(r"LaTeX Error: (.*)", log):
        err("LaTeX error: " + m.group(1))
    for m in re.finditer(r"File `([^']+)' not found", log):
        err("file not found: " + m.group(1))


def tectonic(texfile, outdir, strict=False, own=None, final=True, ext_labels=None):
    os.makedirs(outdir, exist_ok=True)
    r = run(["tectonic", "-X", "compile", "--keep-logs", "--outdir", outdir, texfile])
    log_path = os.path.join(outdir, os.path.splitext(os.path.basename(texfile))[0] + ".log")
    log = open(log_path, encoding="utf-8", errors="replace").read() if os.path.exists(log_path) else ""
    with open(os.path.join(outdir, "tectonic-stdout.txt"), "w") as f:
        f.write(r.stdout + r.stderr)
    if r.returncode != 0:
        err("tectonic failed (exit %d); see %s\n%s" % (r.returncode, log_path, "\n".join(
            l for l in (r.stderr + r.stdout).splitlines() if l.startswith("error"))[:2000]))
    scan_tex_log(log + "\n" + r.stderr, stub_prefixes() if not strict else set(), own, final, ext_labels=ext_labels)
    m = re.search(r"Output written on .*?\((\d+) pages?", log)
    return int(m.group(1)) if m else None


def build_pdf(strict):
    check_figures(True)
    pages = tectonic(os.path.join(ROOT, "book.tex"), DIST, strict)
    src = os.path.join(DIST, "book.pdf")
    if os.path.exists(src):
        shutil.move(src, PDF)
    print("PDF pages:", pages)
    return pages


def pandoc_common(fmt):
    # Keep the legacy flag on the older pandoc packaged by some CI runners.
    help_text = subprocess.check_output(["pandoc", "--help"], text=True)
    style = "--syntax-highlighting" if "--syntax-highlighting" in help_text else "--highlight-style"
    mathml = "--math-method=mathml" if "--math-method" in help_text else "--mathml"
    return ["pandoc", "-f", READER, "--lua-filter", "scripts/pandoc_filter.lua",
            "--metadata-file", "epub/metadata.yaml", "--toc", "--toc-depth=2", mathml,
            style + "=monochrome", "--resource-path=.", "-t", fmt]


def build_epub(strict):
    check_figures(True)
    os.makedirs(DIST, exist_ok=True)
    cmd = pandoc_common("epub3") + ["--css", "epub/epub.css", "--split-level=1",
                                    "--epub-embed-font=web/fonts/lmroman10-regular.woff2",
                                    "--epub-embed-font=web/fonts/lmroman10-bold.woff2",
                                    "-o", EPUB] + sources()
    r = run(cmd)
    (open(os.path.join(DIST, "pandoc-epub.log"), "w")).write(r.stdout + r.stderr)
    if r.returncode != 0:
        err("pandoc (epub) failed: " + r.stderr[-1500:])
    for l in r.stderr.splitlines():
        if "Could not fetch resource" in l or "Could not convert" in l or "[ERROR]" in l:
            err("pandoc epub: " + l)
        elif "[WARNING]" in l:
            warn("pandoc epub: " + l)
    fix_epub_nav_mathml()
    check_epub()


def fix_epub_nav_mathml():
    """pandoc puts MathML in nav.xhtml (math in a heading) but does not declare properties="mathml" for it (OPF-014)"""
    import zipfile, shutil
    if not os.path.exists(EPUB):
        return
    zin = zipfile.ZipFile(EPUB)
    nav = zin.read("EPUB/nav.xhtml").decode("utf-8") if "EPUB/nav.xhtml" in zin.namelist() else ""
    opf = zin.read("EPUB/content.opf").decode("utf-8")
    m = re.search(r'<item\b[^>]*href="nav.xhtml"[^>]*>', opf)
    if "<math" not in nav or not m or "mathml" in m.group(0):
        return
    item = m.group(0)
    new_item = re.sub(r'properties="([^"]*)"', lambda k: 'properties="%s mathml"' % k.group(1), item) \
        if "properties=" in item else item.replace("<item ", '<item properties="mathml" ', 1)
    opf = opf.replace(item, new_item)
    tmp = EPUB + ".tmp"
    with zipfile.ZipFile(tmp, "w") as zout:
        for zi in zin.infolist():
            data = opf.encode("utf-8") if zi.filename == "EPUB/content.opf" else zin.read(zi.filename)
            zout.writestr(zi, data, compress_type=zipfile.ZIP_STORED if zi.filename == "mimetype" else zipfile.ZIP_DEFLATED)
    zin.close()
    shutil.move(tmp, EPUB)


def check_epub():
    import zipfile
    if not os.path.exists(EPUB):
        return
    z = zipfile.ZipFile(EPUB)
    names = z.namelist()
    if names[0] != "mimetype":
        err("epub: mimetype is not the first entry")
    ids, links = set(), []
    for n in names:
        if n.endswith(".xhtml"):
            t = z.read(n).decode("utf-8")
            ids.update((n.split("/")[-1], i) for i in re.findall(r'\bid="([^"]+)"', t))
            for h in re.findall(r'href="([^"]*)"', t):
                links.append((n, h))
    stubs = stub_prefixes()
    for n, h in links:
        if h.startswith("http") or h.startswith("mailto:") or not h:
            continue
        f, _, frag = h.partition("#")
        f = f or n.split("/")[-1]
        f = os.path.basename(f)
        if frag and (f, frag) not in ids:
            (warn if label_in_stub(frag, stubs) else err)("epub: broken link %s -> %s" % (n, h))


def build_html(strict):
    """Multi-page web book (ruling 16). One pandoc run over the whole book (so numbers, labels and cross
    references are global and equal the PDF's), then the output is cut at the level-1 sections into
    index.html, chapters/chNN.html, cheatsheet.html, exercises.html, references.html (build_pages)."""
    check_figures(True)
    os.makedirs(DIST, exist_ok=True)
    if os.path.isdir(HTMLDIR):
        shutil.rmtree(HTMLDIR)
    os.makedirs(HTMLDIR)
    whole = os.path.join(DIST, "pandoc-html-whole.html")
    cmd = pandoc_common("html5") + ["--standalone", "--section-divs", "--template", "html/template.html",
                                    "--metadata", "pagetitle=Modern GPU Programming", "-o", whole] + sources()
    r = run(cmd)
    (open(os.path.join(DIST, "pandoc-html.log"), "w")).write(r.stdout + r.stderr)
    if r.returncode != 0:
        err("pandoc (html) failed: " + r.stderr[-1500:])
        return
    for l in r.stderr.splitlines():
        if "Could not fetch resource" in l or "[ERROR]" in l:
            err("pandoc html: " + l)
        elif "[WARNING]" in l:
            warn("pandoc html: " + l)
    if not os.path.exists(whole):
        return
    for f in ("book.css", "nav.js"):
        shutil.copy(os.path.join(ROOT, "html", f), HTMLDIR)
    for d in ("web", "figures"):
        shutil.copytree(os.path.join(ROOT, d), os.path.join(HTMLDIR, d),
                        ignore=shutil.ignore_patterns("src", "*.py"))
    inject_lab_autosize(HTMLDIR)
    build_pages(whole)
    write_legacy_chapter_redirects()
    check_html(HTMLDIR)


LAB_FIX = """<style>/* added by build_all.py */
body { overflow-x: hidden; }
.lab-box { overflow-x: auto; }
.lab-select, .lab-input, select, input { max-width: 100%; }
.stat-value, .stat-label, .stat-sub { overflow-wrap: anywhere; }
</style>
"""
LAB_AUTOSIZE = """<script>/* added by build_all.py: report the content height to the chapter page (html/nav.js) */
(function () {
  if (window.parent === window) return;
  var last = -1;
  function post() {
    var h = Math.ceil(document.documentElement.getBoundingClientRect().height);
    if (h !== last) { last = h; window.parent.postMessage({ gpuLabHeight: h }, '*'); }
  }
  if (window.ResizeObserver) new ResizeObserver(post).observe(document.documentElement);
  window.addEventListener('load', post); window.addEventListener('resize', post);
  document.addEventListener('DOMContentLoaded', post); post();
})();
</script>
"""


def inject_lab_autosize(htmldir):
    """The lab pages in dist/html/web (copies; the sources in web/ stay as they are) get
    - no web/book.js (it builds the native edition's sidebar, top bar and theme switch, none of which belong in a lab);
    - a few rules so that nothing overflows at 390 px (LAB_FIX);
    - the auto-size snippet."""
    for p in sorted(glob.glob(os.path.join(htmldir, "web", "ch*.html"))):
        t = open(p, encoding="utf-8").read()
        if "gpuLabHeight" in t:
            continue
        t = t.replace('<script src="book.js"></script>', "")
        t = t.replace("</head>", LAB_FIX + "</head>", 1)
        t = t.replace("</body>", LAB_AUTOSIZE + "</body>", 1)
        open(p, "w", encoding="utf-8").write(t)


APP_FILES = {"app:cheatsheet": "cheatsheet.html", "app:references": "references.html", "app:exercises": "exercises.html"}


def split_sections(body, level):
    """top-level <section ... class="levelN"> blocks of an html fragment: list of (id, html)"""
    out, depth, start, sid = [], 0, None, None
    for m in re.finditer(r"<section\b([^>]*)>|</section>", body):
        if m.group(0).startswith("</"):
            depth -= 1
            if depth == 0 and start is not None:
                out.append((sid, body[start:m.end()]))
                start = None
        else:
            if depth == 0 and ('level%d' % level) in m.group(1):
                start = m.start()
                sid = (re.search(r'\bid="([^"]*)"', m.group(1)) or [None, ""])[1]
            depth += 1
    return out


def short_title(t):
    """long chapter title -> short sidebar title when html/short-titles.json has no entry: cut at the first ': ' or ' (' or ','"""
    t = re.split(r":\s| \(|,\s", t, 1)[0]
    t = re.sub(r"^(Chapter|Appendix) \w+\s*", "", t)
    return t if len(t) <= 56 else t[:55].rstrip() + "…"


REF_CATEGORIES = [
    ("hw", "1.1 GPU Architecture, Hardware Specs & Roofline"),
    ("isa", "1.2 PTX, SASS, Memory Model, Profilers & Sanitizer"),
    ("cute", "1.3 CuTe Python DSL, Layout Algebra & CUTLASS"),
    ("gemm", "1.4 Shared Memory Swizzling, GEMM, TMA & Blackwell tcgen05 / NVFP4"),
    ("compilers", "1.5 Kernel Fusion and PyTorch Integration"),
    ("systems", "1.6 FlashAttention, Distributed Scaling, Serving & MoE"),
    ("megakernels", "1.7 Megakernels, Persistent Scheduling, Compiler Internals & Courses"),
]

REF_CHIPS = [
    ("all", "All"),
    ("hw", "Hardware & Roofline"),
    ("isa", "PTX, SASS & Profiling"),
    ("cute", "CuTe & CUTLASS"),
    ("gemm", "GEMM, Swizzle & tcgen05"),
    ("compilers", "Fusion and PyTorch"),
    ("systems", "Attention, Serving & MoE"),
    ("megakernels", "Megakernels & Compilers"),
]


def norm_ref_url(u):
    u = htmlmod.unescape(u).strip()
    u = re.sub(r"^http://", "https://", u)
    u = u.rstrip("/")
    u = u.replace("https://docs.nvidia.com/cutlass/media/", "https://docs.nvidia.com/cutlass/latest/media/")
    u = re.sub(r"^https://raw\.githubusercontent\.com/NVIDIA/cutlass/main/", "https://github.com/NVIDIA/cutlass/blob/main/", u)
    u = re.sub(r"^https://github\.com/NVIDIA/cutlass/blob/[0-9a-f]{40}/", "https://github.com/NVIDIA/cutlass/blob/main/", u)
    u = re.sub(r"^https://docs\.pytorch\.org/docs/(?:2\.\d+|main)/(?:user_guide/torch_compiler/)?", "https://docs.pytorch.org/docs/stable/", u)
    return u


def classify_ref_card(url, text):
    s = (url + " " + text).lower()
    if any(k in s for k in ("mlir", "nvptx", "llvm.org", "2002.11054", "cluster-launch-control", "cluster launch control",
                            "stream-k", "2301.03598", "no-bubbles", "megakernel", "mirage", "mlsyscourse", "mlsysbook")):
        return "megakernels"
    if any(k in s for k in ("flashattention", "flash-attention", "flash3", "flash4", "2205.14135", "2307.08691", "2407.08608",
                            "2603.05451", "1805.02867", "online normalizer", "sparse attention", "2502.11089", "2505.13389",
                            "nccl", "nvshmem", "fsdp", "megatron", "vllm", "pagedattention", "2309.06180", "ultrascale",
                            "scaling-book/gpus", "deepseek", "2412.19437", "flashinfer", "grouped_blockscaled", "sm103_blockscaled",
                            "distributed", "cuda-graphs", "cuda_graphs", "cuda graphs")):
        return "systems"
    if any(k in s for k in ("triton", "cutile", "cuda-tile", "helion", "tilelang", "cuda.core", "cuda-python",
                            "torch.compile", "torch_compiler", "torchdynamo", "inductor", "pytorch2-2.pdf",
                            "torch.library", "library.html", "pytorch/ao")):
        return "compilers"
    if any(k in s for k in ("compute-sanitizer", "nsight", "ptx", "parallel-thread-execution", "cuda-binary-utilities",
                            "cuobjdump", "nvdisasm", "godbolt", "maxas", "cuassembler", "determinism", "randomness",
                            "memory model", "race-conditions", "nvcc")):
        return "isa"
    if any(k in s for k in ("tcgen05", "tmem", "nvfp4", "2310.10537", "microscaling", "wgmma", "hopper-tma", "tma",
                            "swizzle", "shared-memory-bank", "shared memory", "transpose", "sgemm", "cuda-mmm",
                            "matrix-multiplication", "outperforming-cublas", "70_blackwell", "dense_gemm", "sm90_pipeline",
                            "sm100_pipeline", "copy_sm75", "mma_sm80", "mma_sm90", "mma_sm100", "tensor-cores", "tensor cores")):
        return "gemm"
    if any(k in s for k in ("cutlass", "cute", "layout", "int_tuple", "00_quickstart", "01_layout", "02_layout", "03_tensor")):
        return "cute"
    return "hw"


def make_ref_slug(canon_url, used):
    m_arx = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", canon_url)
    if m_arx:
        base = "ref-arxiv-" + m_arx.group(1).replace(".", "-")
    else:
        tail = re.sub(r"^https?://", "", canon_url)
        slug = re.sub(r"[^a-z0-9]+", "-", tail.lower()).strip("-")
        if len(slug) > 48:
            slug = slug[:36].rstrip("-") + "-" + hashlib.sha1(canon_url.encode("utf-8")).hexdigest()[:6]
        base = "ref-" + (slug or "src")
    out = base
    k = 2
    while out in used:
        out = "%s-%d" % (base, k)
        k += 1
    used.add(out)
    return out


REFENTRY_RE = re.compile(r'<div class="refentry"[^>]*>(.*?)</div>', re.S)


def enhance_references_and_citations(pages, rel):
    """Ensure every chapter citation resolves to an anchored #ref-... card on references.html,
    deduplicate & group references.html into 7 readable domain sections, and add offline search/filter UI."""
    ref_page = next((p for p in pages if p["file"] == "references.html"), None)
    if not ref_page:
        return
    # 1. Scan all chapter pages for Further Reading refentries and external URLs
    cited_by = {}       # canon_url -> list of (badge, file)
    ch_cards = {}       # canon_url -> inner html of <div class="refentry">...</div>
    for p in pages:
        if not p["file"].startswith("chapters/"):
            continue
        seen_in_ch = set()
        for m in REFENTRY_RE.finditer(p["html"]):
            inner = m.group(1)
            um = re.search(r'<a\b[^>]*\bhref="([^"]+)"', inner)
            if not um or not um.group(1).startswith("http"):
                continue
            cu = norm_ref_url(um.group(1))
            ch_cards.setdefault(cu, inner)
            if cu not in seen_in_ch:
                seen_in_ch.add(cu)
                cited_by.setdefault(cu, []).append((p["badge"], p["file"]))
        for um in re.finditer(r'<a\b[^>]*\bhref="(https?://[^"#]+)"', p["html"]):
            cu = norm_ref_url(um.group(1))
            if cu not in seen_in_ch:
                seen_in_ch.add(cu)
                cited_by.setdefault(cu, []).append((p["badge"], p["file"]))

    # 2. Extract refentries from references.html, deduplicate by canonical URL, and add any missing chapter cards
    cards_by_cu = {}    # cu -> (raw_url, inner_html)
    cu_order = []
    for m in REFENTRY_RE.finditer(ref_page["html"]):
        inner = m.group(1)
        um = re.search(r'<a\b[^>]*\bhref="([^"]+)"', inner)
        raw_u = um.group(1) if um else ""
        cu = norm_ref_url(raw_u) if raw_u else ("raw-" + str(len(cu_order)))
        if cu not in cards_by_cu:
            cu_order.append(cu)
            cards_by_cu[cu] = (raw_u, inner)
        else:
            # Prefer pinned commit URL or longer description over raw/unpinned duplicate
            prev_u, prev_in = cards_by_cu[cu]
            if ("raw.githubusercontent.com" in prev_u and "github.com" in raw_u) or (len(inner) > len(prev_in) + 20 and "raw.githubusercontent.com" not in raw_u):
                cards_by_cu[cu] = (raw_u, inner)
    for cu, inner in ch_cards.items():
        if cu not in cards_by_cu:
            um = re.search(r'<a\b[^>]*\bhref="([^"]+)"', inner)
            cu_order.append(cu)
            cards_by_cu[cu] = (um.group(1) if um else cu, inner)

    # 3. Assign deterministic #ref-... anchors and group into 7 readable topic sections
    used_ids = set()
    cu_to_id = {}
    grouped = {cat: [] for cat, _ in REF_CATEGORIES}
    counts_by_chapter = {}
    for cu in cu_order:
        raw_u, inner = cards_by_cu[cu]
        rid = make_ref_slug(cu, used_ids)
        cu_to_id[cu] = rid
        plain_txt = re.sub(r"<[^>]+>", " ", inner)
        cat = classify_ref_card(raw_u, plain_txt)
        cites = cited_by.get(cu, [])
        if cites:
            for badge, _ in cites:
                counts_by_chapter[badge] = counts_by_chapter.get(badge, 0) + 1
            links = ", ".join('<a href="%s">Ch %s</a>' % (rel("references.html", cf), cb) for cb, cf in cites)
            cite_html = '<span class="ref-cited-in"><span class="ref-sep">&middot;</span>Cited in %s</span>' % links
            inner = re.sub(r"</p>", cite_html + "</p>", inner, count=1)
        grouped[cat].append('<div class="refentry" id="%s">%s</div>' % (rid, inner.strip()))

    total_cards = sum(len(v) for v in grouped.values())
    chips_html = "".join(
        '<button type="button" class="ref-chip%s" data-cat="%s">%s</button>' % (" active" if c == "all" else "", c, lbl)
        for c, lbl in REF_CHIPS
    )
    toolbar_html = (
        '<div class="ref-toolbar" id="ref-toolbar">'
        '<div class="ref-search-row">'
        '<input type="search" class="ref-search-input" placeholder="Filter by title, author, topic, arXiv ID, or Ch NN…" aria-label="Filter sources">'
        '<span class="ref-count">Showing %d of %d sources</span>'
        '</div>'
        '<div class="ref-chips">%s</div>'
        '</div>'
    ) % (total_cards, total_cards, chips_html)

    # Keep the Pandoc heading IDs as well as the web filter's ref-group IDs.
    # REF_CATEGORIES follows the seven numbered topics in the manuscript.
    library = ref_page["html"].split('id="app:ref-library"', 1)[-1].split('id="app:reading-order"', 1)[0]
    topic_ids = re.findall(r'<section\s+id="([^"]+)"\s+class="level3"', library)
    if len(topic_ids) != len(REF_CATEGORIES):
        raise ValueError("Expected one manuscript heading per reference category")
    groups_html = []
    for (cat, gtitle), topic_id in zip(REF_CATEGORIES, topic_ids):
        items = grouped[cat]
        if not items:
            continue
        groups_html.append(
            '<div class="ref-group" id="ref-group-%s" data-ref-cat="%s">'
            '<h3 id="%s"><span>%s</span><span class="ref-group-count">%d</span></h3>'
            '<div class="refcards">\n%s\n</div>'
            '</div>' % (cat, cat, topic_id, gtitle, len(items), "\n".join(items))
        )
    replacement_library = toolbar_html + "\n" + "\n".join(groups_html)
    rhtml = ref_page["html"]
    rhtml = re.sub(r"(<h2[^>]*>)\s*1\.\s*Search sources\s*(</h2>)", r"\g<1>1. Verified Source Library\g<2>", rhtml, count=1)
    rhtml = re.sub(r"(<h2[^>]*>\s*2\.\s*)17-week reading order(\s*</h2>)", r"\g<1>17-Chapter Reading Order\g<2>", rhtml, count=1)
    rhtml = re.sub(r"(<h2[^>]*>\s*2\.\s*)17-chapter reading order(\s*</h2>)", r"\g<1>17-Chapter Reading Order\g<2>", rhtml, count=1)
    rhtml = rhtml.replace("For each week, the page shows", "For each chapter, the table below lists")
    rhtml = re.sub(r"(<th[^>]*>\s*<strong>)Week(</strong>\s*</th>)", r"\g<1>Order\g<2>", rhtml, count=1)
    rhtml = re.sub(r"(<td[^>]*>)\s*Week\s+(\d+)\s*(</td>)", r"\g<1>Step \2\g<3>", rhtml)
    rhtml = re.sub(
        r"<p>Click a source title to open the original in a new tab\.\s*Press the[^<]*</p>",
        "<p>Click any chapter title below to jump to that chapter, or click its source count to filter the library above.</p>",
        rhtml,
    )
    # Replace the static source-library section body in references.html with the interactive grouped library
    if 'id="app:ref-library"' in rhtml:
        rhtml = re.sub(
            r'(<section id="app:ref-library"[^>]*>\s*<h2[^>]*>.*?</h2>).*?(?=</section>\s*<section id="app:reading-order")',
            lambda m: m.group(1) + "\n" + replacement_library + "\n",
            rhtml,
            count=1,
            flags=re.S,
        )
    else:
        rhtml = re.sub(r'<div class="refcards">.*?</div>\s*(?=</section>)', lambda _: replacement_library + "\n", rhtml, count=1, flags=re.S)
    # Link CH01..CH17 in the reading-order table directly to chapters/ch01.html..ch17.html and wire data-ref-filter on the Sources count cell
    rhtml = re.sub(
        r"(?:CH(\d\d)\s*(?:&middot;|·)\s*([^<]+))(</td>\s*<td[^>]*>)\s*(\d+)\s*(</td>)",
        lambda m: '<a href="chapters/ch%s.html"><strong>Ch %s · %s</strong></a>%s<a href="#ref-toolbar" data-ref-filter="Ch %s" title="Filter sources cited in Ch %s">%s</a>%s' % (
            m.group(1), m.group(1), m.group(2).strip(), m.group(3), m.group(1), m.group(1), counts_by_chapter.get(m.group(1), 0), m.group(5)
        ),
        rhtml,
    )
    ref_page["html"] = rhtml

    # 4. Link every chapter's Further Reading refentries directly to its #ref-... anchor on references.html
    for p in pages:
        if not p["file"].startswith("chapters/"):
            continue
        ref_rel = rel(p["file"], "references.html")
        def link_ch_card(m):
            inner = m.group(1)
            um = re.search(r'<a\b[^>]*\bhref="([^"]+)"', inner)
            if not um or not um.group(1).startswith("http"):
                return m.group(0)
            rid = cu_to_id.get(norm_ref_url(um.group(1)))
            if not rid:
                return m.group(0)
            badge = '<span class="ref-sep">&middot;</span><a class="ref-lib-link" href="%s#%s">In References &rarr;</a>' % (ref_rel, rid)
            inner = re.sub(r"</p>", badge + "</p>", inner, count=1)
            return '<div class="refentry">%s</div>' % inner
        p["html"] = REFENTRY_RE.sub(link_ch_card, p["html"])


def bundle_kernel_labs():
    """Keep sibling imports and the CPU tests runnable away from the checkout."""
    import zipfile

    files = {
        "labs/ch01": ("one_head", "one_row"),
        "labs/ch02": ("model",),
        "labs/ch06": ("model",),
        "labs/ch07": ("trace", "gemm", "cute", "cute_blackwell_dense_gemm", "lab"),
        "labs/ch10": ("trace", "rmsnorm", "cute", "lab"),
        "labs/ch11": ("trace", "fa4", "cute", "lab", "model"),
        "labs/ch13": ("lab", "cute"),
        "exercises": ("test_rmsnorm_path", "test_gemm_path", "test_fa4_path"),
    }
    with zipfile.ZipFile(os.path.join(HTMLDIR, "web", "kernel-labs.zip"),
                         "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(os.path.join(ROOT, "labs", "KERNELS.md"), "README.md")
        for directory, modules in files.items():
            for module in modules:
                name = f"{directory}/{module}.py"
                archive.write(os.path.join(ROOT, name), name)


def kernel_path(groups, pages, where):
    """Build the overview and attach local navigation to the actual Pandoc headings.

    Use manuscript IDs throughout. The usual fix() pass resolves links after
    splitting, including links that stay on this page or return to an earlier one.
    """
    steps = [step for group in groups for step in group["steps"]]
    chapter_numbers = {p["file"]: p["num"] for p in pages}
    escape = htmlmod.escape
    nav, bands = {}, []

    def direction(which, step, current):
        chapter = ""
        if step:
            anchor, title = step
            url = "#" + anchor
            if where[anchor] != where[current]:
                chapter = f" · Chapter {int(chapter_numbers[where[anchor]])}"
        elif which == "prev":
            url, title = "../index.html#kernel-path", "All three kernels"
        else:
            url, title = "#kernel-exercises", "Boundary tests"
        label = "&larr; Previous" + chapter if which == "prev" else "Next" + chapter + " &rarr;"
        return (f'<a class="path-{which}" href="{escape(url)}">'
                f'<span>{label}</span>{escape(title)}</a>')

    def controls(anchor, position, before, after, topic="Kernel path"):
        if anchor in nav:
            raise ValueError("Duplicate kernel path entry: " + anchor)
        checkpoint = "try-" + anchor.removeprefix("ch04:")
        if where.get(checkpoint) != where[anchor]:
            raise ValueError("Missing local question for " + anchor)
        nav[anchor] = (
            f'<nav class="kernel-step" aria-label="Kernel path, {position}">'
            + direction("prev", before, anchor)
            + f'<div class="path-home"><a href="../index.html#kernel-path">{escape(topic)} · {position}</a>'
            + f'<a class="path-try" href="#{checkpoint}">Try a change &darr;</a></div>'
            + direction("next", after, anchor) + '</nav>'
        )

    overview = ("one-head", "Two tokens through one head")
    controls(overview[0], "Overview", None, steps[0])
    i = 0
    for group in groups:
        items = []
        for anchor, title in group["steps"]:
            controls(anchor, f"{i+1} of {len(steps)}", steps[i-1] if i else overview,
                     steps[i+1] if i+1 < len(steps) else None, group["name"])
            i += 1
            items.append(f'<li><a href="#{escape(anchor)}"><span>{i:02}</span>{escape(title)}</a></li>')
        if "optional" in group:
            anchor, title = group["optional"]
            controls(anchor, "Optional", steps[i-1], steps[i] if i < len(steps) else None, group["name"])
            items.append(f'<li><a href="#{escape(anchor)}"><span>+</span>Optional · {escape(title)}</a></li>')
        bands.append(
            '<div class="path-group"><div>'
            f'<h3>{escape(group["name"])}</h3><p>{escape(group["question"])}</p></div>'
            f'<ul>{"".join(items)}</ul></div>'
        )

    def insert(match):
        return match[0] + nav.pop(match[1], "")

    for p in pages:
        p["html"] = re.sub(r'<section id="([^"]+)"[^>]*>\s*<h[23]\b[^>]*>.*?</h[23]>',
                           insert, p["html"], flags=re.S)
    if nav:
        raise ValueError("Kernel path needs level 2 or 3 headings: " + ", ".join(nav))
    return ('<section id="kernel-path" aria-labelledby="path-title">'
            '<h2 id="path-title">Follow the three kernels</h2>'
            '<p>Start with <a href="#one-head">two tokens through one attention head</a>. '
            'At each stop, predict one change before opening the solution. Follow the link below it to continue.</p>'
            + "".join(bands) +
            '<p class="path-download"><a href="web/kernel-labs.zip" download>Download the three labs (ZIP)</a>. '
            'The two-token example runs with plain Python. The README covers the CPU checks and GPU runs.</p>'
            '<p class="path-download"><a href="web/numpy-examples.zip" download>Download the NumPy examples (ZIP)</a>. '
            'Unzip, install NumPy and run <code>python3 ch01/two_tokens.py</code>. '
            'Each file combines the steps of one example, including its checks.</p></section>')


def offline_downloads(inner):
    """File URLs may open instead of saving. Embed one copy per distinct script."""
    import base64

    names = set(re.findall(r'href="(?:\.\./)?web/listings/(labs/ch\d\d/\w+\.py)\.txt" download=', inner))
    if not names:
        return ""
    files = {}
    for name in sorted(names):
        with open(os.path.join(HTMLDIR, "web", "listings", name + ".txt"), "rb") as src:
            files[name] = base64.b64encode(src.read()).decode("ascii")
    return '<script type="application/json" id="offline-labs">' + json.dumps(files) + '</script>\n'


def build_pages(whole):
    t = open(whole, encoding="utf-8").read()
    # Bundle only the files attached to listings. Serve them as plain text,
    # with the original filename supplied by the link's download attribute.
    for name in sorted(set(re.findall(r'href="web/listings/([^"]+)\.txt"', t))):
        if not re.fullmatch(r"labs/ch\d{2}/\w+\.py", name) or ".." in name:
            raise ValueError("Invalid lab source path: " + name)
        source = os.path.realpath(os.path.join(ROOT, name))
        if not source.startswith(os.path.join(ROOT, "labs", "")):
            raise ValueError("Lab source outside labs: " + name)
        dest = os.path.join(HTMLDIR, "web", "listings", name + ".txt")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(source, dest)
    toc = re.search(r"<!--TOC-->(.*?)<!--/TOC-->", t, re.S).group(1)
    body = re.search(r"<!--BODY-->(.*?)<!--/BODY-->", t, re.S).group(1)
    secs = split_sections(body, 1)
    pages = []          # dicts: file, id, title, html
    n = 0
    for sid, h in secs:
        title = re.sub(r"<[^>]+>", "", re.sub(r"<annotation.*?</annotation>", "", re.search(r"<h1[^>]*>(.*?)</h1>", h, re.S).group(1), flags=re.S))
        title = re.sub(r"\s+", " ", htmlmod.unescape(title)).strip()
        if sid in APP_FILES:
            f = APP_FILES[sid]
        else:
            n += 1
            f = "chapters/ch%02d.html" % n
        pages.append({"file": f, "id": sid, "title": title, "html": h})
    def rel(frm, to):
        return os.path.relpath(to, os.path.dirname(frm) or ".")
    short = json.load(open(os.path.join(ROOT, "html", "short-titles.json"), encoding="utf-8"))
    parts_meta = short.get("_parts", [])
    parts_by_id = {pm["id"]: pm for pm in parts_meta}
    landing_meta = short.get("_landing", {})
    last_part = ["", ""]
    for p in pages:
        key = os.path.basename(p["file"])[:-5]
        e = short.get(key)
        m = re.match(r"ch(\d\d)$", key)
        if e:
            p["short"] = e["title"]
            p["part"] = e["part"]
            p["part_id"] = e.get("part_id", "appendices")
            p["badge"] = e.get("badge", m.group(1) if m else "")
            p["summary"] = e.get("summary", "")
        else:
            p["short"] = short_title(p["title"])
            p["part"] = last_part[0] or "Appendices"
            p["part_id"] = last_part[1] or "appendices"
            p["badge"] = m.group(1) if m else ""
            p["summary"] = ""
        last_part[0], last_part[1] = p["part"], p["part_id"]
        p["num"] = m.group(1) if m else p["badge"]
        # Add clickable Part breadcrumb into chapter h1 eyebrow
        pm = parts_by_id.get(p["part_id"])
        if pm and p["file"].startswith("chapters/"):
            pcrumb = '<a class="part-crumb" href="%s">%s</a><span aria-hidden="true">&middot;</span>' % (
                rel(p["file"], pm["file"]), htmlmod.escape(pm["label"])
            )
            p["html"] = re.sub(
                r'(<h1[^>]*>\s*<span class="chapter-number">)(.*?)(</span>)',
                lambda m_h: '%s%s<span>%s</span>%s' % (m_h.group(1), pcrumb, m_h.group(2), m_h.group(3)),
                p["html"],
                count=1,
            )
        if p["file"] == "cheatsheet.html":
            cheat_bar = (
                '<div class="cheat-toolbar">'
                '<button type="button" class="cheat-toggle-btn" id="cheat-quiz-toggle" aria-pressed="false">Quiz / Hide Answers</button>'
                '<span>Hide values and formulas. Select a hidden item to check your prediction.</span>'
                '</div>'
            )
            p["html"] = re.sub(r'(<div class="chapterlead">.*?</div>)', r"\1\n" + cheat_bar, p["html"], count=1, flags=re.S)

    enhance_references_and_citations(pages, rel)

    # Extract clean h2 subsections after references/appendix heading normalization so sidebar & part pages match
    for p in pages:
        subs = []
        inner = p["html"][p["html"].index(">") + 1:p["html"].rindex("</section>")]
        for sid2, h2 in split_sections(inner, 2):
            tt = re.sub(r"<[^>]+>", "", re.sub(r"<annotation.*?</annotation>", "", re.search(r"<h2[^>]*>(.*?)</h2>", h2, re.S).group(1), flags=re.S))
            subs.append((sid2, re.sub(r"\s+", " ", htmlmod.unescape(tt)).strip()))
        p["subs"] = subs

    where = {}          # element id -> page file
    for p in pages:
        for i in re.findall(r'\bid="([^"]+)"', p["html"]):
            where[i] = p["file"]
    def fix(frag, frm):
        up = "../" if "/" in frm else ""
        def hrefsub(m):
            i = m.group(1)
            tgt = where.get(i)
            if tgt is None:
                return m.group(0)
            if tgt == frm and frag is not toc:
                return m.group(0)
            return 'href="%s#%s"' % (rel(frm, tgt), i)
        frag = re.sub(r'href="#([^"]+)"', hrefsub, frag)
        frag = re.sub(r'\b(src|href|poster)="((?:web|figures)/)', lambda m: '%s="%s%s' % (m.group(1), up, m.group(2)), frag)
        return frag

    from numpy_examples import write_archive
    write_archive(os.path.join(HTMLDIR, "web", "numpy-examples.zip"))
    bundle_kernel_labs()
    route = short["_route"]
    path_html = fix(kernel_path(route, pages, where), "index.html")
    first_step = "one-head"
    start_url = where[first_step] + "#" + first_step

    # Group pages by part_id preserving document order
    part_groups = []
    seen_pids = {}
    for p in pages:
        pid = p["part_id"]
        if pid not in seen_pids:
            seen_pids[pid] = []
            part_groups.append((pid, p["part"], seen_pids[pid]))
        seen_pids[pid].append(p)

    def sidebar_chrome(cur_file, cur_page=None, cur_part_id=None):
        up = "../" if "/" in cur_file else ""
        items = [
            '<li class="overview-item%s"><a href="%sindex.html"><span class="num">&bull;</span><span class="t">Book overview</span></a></li>'
            % (" current-page" if cur_file == "index.html" else "", up)
        ]
        items.append(
            f'<li class="overview-item path-index"><a href="{up}index.html#kernel-path">'
            '<span class="num">&rarr;</span><span class="t">Kernel path</span></a></li>'
        )
        items.append(fix(
            '<li class="overview-item"><a href="#one-head"><span class="num">0</span>'
            '<span class="t">Two tokens through one head</span></a></li>', cur_file))
        for i, group in enumerate(route, 1):
            anchor = group["steps"][0][0]
            items.append(fix(
                f'<li class="overview-item"><a href="#{anchor}"><span class="num">{i}</span>'
                f'<span class="t">{htmlmod.escape(group["name"])}</span></a></li>', cur_file))
        items.append(
            '<li class="overview-item%s"><a href="%svisuals.html"><span class="num">&bull;</span><span class="t">Visual Index</span></a></li>'
            % (" current-page" if cur_file == "visuals.html" else "", up)
        )
        for pid, plabel, plist in part_groups:
            pm = parts_by_id.get(pid)
            is_active_part = (cur_part_id == pid) or (cur_page is not None and cur_page["part_id"] == pid)
            if pm:
                phref = rel(cur_file, pm["file"])
                pcls = " is-current-part" if cur_file == pm["file"] else ""
                phead = '<a class="part-link%s" href="%s">%s</a>' % (pcls, phref, htmlmod.escape(plabel))
            else:
                phead = '<span class="part-link">%s</span>' % htmlmod.escape(plabel)
            ch_items = []
            for p in plist:
                href = rel(cur_file, p["file"])
                label = '<span class="num">%s</span><span class="t">%s</span>' % (htmlmod.escape(p["num"]), htmlmod.escape(p["short"])) if p["num"] else '<span class="t">%s</span>' % htmlmod.escape(p["short"])
                if p is cur_page:
                    subs_li = "".join('<li><a href="#%s">%s</a></li>' % (sid2, htmlmod.escape(tt)) for sid2, tt in p["subs"])
                    ch_items.append('<li class="current"><details open><summary><a href="%s">%s</a></summary><ul>%s</ul></details></li>' % (href, label, subs_li))
                else:
                    ch_items.append('<li><a href="%s">%s</a></li>' % (href, label))
            items.append(
                '<li class="part-wrap"><details class="part-details" data-part="%s" open>'
                '<summary class="part-summary%s">%s<span class="part-caret" aria-hidden="true"></span></summary>'
                '<ul class="part-chapters">%s</ul>'
                '</details></li>' % (pid, " active-part" if is_active_part else "", phead, "".join(ch_items))
            )
        return (
            '<button id="sidebar-toggle" type="button" aria-label="Toggle chapter list" aria-expanded="true">&#9776;</button>'
            '<div id="sidebar-backdrop"></div>'
            '<aside class="sidebar" id="sidebar">'
            '<a class="home" href="%sindex.html">Modern GPU Programming<span class="home-sub">CuTe Python &middot; Blackwell B300</span></a>'
            '<ul>%s</ul></aside>' % (up, "".join(items))
        )

    visual_ids = re.compile(r'<figure id="(c[0-9]{2}-[a-z0-9-]+)" class="visual"')

    def page(frm, title, inner, extra=""):
        up = "../" if "/" in frm else ""
        visuals = visual_ids.findall(inner)
        scripts = ['nav.js']
        if frm == "chapters/ch01.html":
            scripts.append("web/one-head.js")
        if any('id="try-' + name + '"' in inner for name in
               ("rmsnorm-reduce", "lane-grid", "gemm-start", "fa4-start")):
            scripts.append("web/traces.js")
        if visuals:
            scripts.extend('web/visuals/' + name + '.js' for name in ['draw', *visuals, 'viewer'])
        tags = offline_downloads(inner) + '\n'.join(
            '<script src="%s%s"></script>' % (up, script) for script in scripts)
        return ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
                '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                '<title>%s</title>\n<link rel="stylesheet" href="%sbook.css">\n</head>\n<body>\n%s'
                '<main class="book">\n%s\n</main>\n%s\n</body>\n</html>\n'
                % (htmlmod.escape(title), up, extra, inner, tags))

    def pager_html(frm, prev_pair, next_pair, part_meta=None):
        prev_h = ('<a rel="prev" href="%s"><span class="dir">&larr; Previous</span><span class="t">%s</span></a>'
                  % (rel(frm, prev_pair[0]), htmlmod.escape(prev_pair[1]))) if prev_pair else "<span></span>"
        next_h = ('<a rel="next" href="%s"><span class="dir">Next &rarr;</span><span class="t">%s</span></a>'
                  % (rel(frm, next_pair[0]), htmlmod.escape(next_pair[1]))) if next_pair else "<span></span>"
        if part_meta:
            mid_h = '<span class="pager-center"><a href="%s">%s</a><span>&middot;</span><a class="contents" href="%s">Contents</a></span>' % (
                rel(frm, part_meta["file"]), htmlmod.escape(part_meta["roman"]), rel(frm, "index.html")
            )
        else:
            mid_h = '<a class="contents" href="%s">Contents</a>' % rel(frm, "index.html")
        return '<nav class="pager">%s%s%s</nav>' % (prev_h, mid_h, next_h)

    # Build from actual reading order. Chapter filenames and historical figure
    # numbers can differ. All links still work in an offline, script-free reader.
    with open(os.path.join(ROOT, "web", "manifest.json"), encoding="utf-8") as f:
        visuals = {k: v for k, v in json.load(f).items() if v["type"] == "visual"}
    catalog, options, seen = [], [], []
    for p in pages:
        ids = visual_ids.findall(p["html"])
        if not ids:
            continue
        seen.extend(ids)
        chapter = htmlmod.escape(p["num"] + "  " + p["short"])
        options.append(f'<option value="{p["num"]}">{chapter}</option>')
        cards = []
        for vid in ids:
            title = htmlmod.escape(visuals[vid]["title"])
            cards.append(
                f'<a class="visual-card" href="{p["file"]}#{vid}">'
                f'<img src="figures/{vid}.png" loading="lazy" alt="">'
                f'<span>{title}</span></a>'
            )
        catalog.append(
            f'<section class="visual-group" data-chapter="{p["num"]}"><h2>{chapter}</h2>'
            f'<div class="visual-grid">{"".join(cards)}</div></section>'
        )
    if sorted(seen) != sorted(visuals):
        err("Each visual must appear in exactly one chapter")
    contents = (
        '<header class="visual-intro"><h1>Visual Index</h1>'
        '<p>Choose a question to open the example in its chapter.</p></header>'
        '<div class="visual-filter" hidden>'
        '<input type="search" aria-label="Search examples" placeholder="Find a topic or question">'
        f'<select aria-label="Chapter"><option value="">All chapters</option>{"".join(options)}</select>'
        '<output aria-live="polite"></output></div>' + "".join(catalog)
    )
    with open(os.path.join(HTMLDIR, "visuals.html"), "w", encoding="utf-8") as f:
        f.write(page("visuals.html", "Visual Index | Modern GPU Programming", contents, sidebar_chrome("visuals.html")))

    # 1. Write chapter & appendix pages
    for i, p in enumerate(pages):
        prev_pair = (pages[i - 1]["file"], pages[i - 1]["short"]) if i > 0 else ("index.html", "Book overview")
        next_pair = (pages[i + 1]["file"], pages[i + 1]["short"]) if i + 1 < len(pages) else None
        pn = pager_html(p["file"], prev_pair, next_pair, parts_by_id.get(p["part_id"]))
        inner = pn + fix(p["html"], p["file"]) + pn
        side = sidebar_chrome(p["file"], cur_page=p)
        out = os.path.join(HTMLDIR, p["file"])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        open(out, "w", encoding="utf-8").write(page(p["file"], "%s | Modern GPU Programming" % p["title"], inner, side))

    # 2. Write Part I-VIII overview pages (parts/part-1.html .. parts/part-8.html)
    os.makedirs(os.path.join(HTMLDIR, "parts"), exist_ok=True)
    for idx_pm, pm in enumerate(parts_meta):
        pid, pfile = pm["id"], pm["file"]
        plist = seen_pids.get(pid, [])
        first_idx = pages.index(plist[0]) if plist else 0
        prev_pair = (pages[first_idx - 1]["file"], pages[first_idx - 1]["short"]) if first_idx > 0 else ("index.html", "Book overview")
        next_pair = (plist[0]["file"], "Ch %s · %s" % (plist[0]["badge"], plist[0]["short"])) if plist else None
        pn = pager_html(pfile, prev_pair, next_pair)
        cards = []
        for p in plist:
            ch_href = rel(pfile, p["file"])
            sec_lis = "".join('<li><a href="%s#%s">%s</a></li>' % (ch_href, sid2, htmlmod.escape(tt)) for sid2, tt in p["subs"])
            cards.append(
                '<article class="part-ch-card">'
                '<div class="ch-eyebrow"><span>Chapter %s</span><a class="part-badge" href="%s">Self-check</a></div>'
                '<h2><a href="%s">%s</a></h2>'
                '<p class="part-ch-desc">%s</p>'
                '%s'
                '</article>' % (
                    htmlmod.escape(p["badge"]),
                    ch_href + "#recall-" + p["badge"],
                    ch_href,
                    htmlmod.escape(p["short"]),
                    htmlmod.escape(p["summary"]),
                    ('<ul class="part-ch-secs">%s</ul>' % sec_lis) if sec_lis else "",
                )
            )
        part_body = (
            pn +
            '<section class="part-page-header">'
            '<h1><span class="chapter-number"><span>%s</span></span>'
            '<span class="chapter-title">%s</span></h1>'
            '<p class="part-page-lead">%s</p>'
            '</section>' % (
                htmlmod.escape(pm["roman"]),
                htmlmod.escape(pm["title"]),
                htmlmod.escape(pm["lead"]),
            ) +
            "".join(cards) +
            pn
        )
        open(os.path.join(HTMLDIR, pfile), "w", encoding="utf-8").write(
            page(pfile, "%s | Modern GPU Programming" % pm["label"], part_body, sidebar_chrome(pfile, cur_part_id=pid))
        )

    # 3. Build the home page (index.html)
    what_ps = "".join("<p>%s</p>" % htmlmod.escape(par) for par in landing_meta.get("what", []))
    hero_html = (
        '<header class="book-title">'
        '<h1 class="title">Modern GPU Programming</h1>'
        '<p class="subtitle">%s</p>'
        '<div class="hero-lead">%s</div>'
        '<div class="hero-actions">'
        f'<a class="btn-primary" href="{start_url}">Trace two tokens &rarr;</a>'
        '<a class="btn-quiet" href="#kernel-path">Kernel path</a><span class="sep">&middot;</span>'
        '<a class="btn-quiet" href="exercises.html#return-practice">Mixed practice</a><span class="sep">&middot;</span>'
        '<a class="btn-quiet" href="visuals.html">Visual Index</a><span class="sep">&middot;</span>'
        '<a class="btn-quiet" href="#curriculum-map">All chapters</a><span class="sep">&middot;</span>'
        '<a class="btn-quiet" href="cheatsheet.html">Cheat Sheet</a><span class="sep">&middot;</span>'
        '<a class="btn-quiet" href="references.html">References</a><span class="sep">&middot;</span>'
        '<a class="btn-quiet" href="exercises.html">Exercises</a>'
        '</div>'
        '</header>' % (htmlmod.escape(landing_meta.get("subtitle", "")), what_ps)
    )
    orient_html = fix(
        '<section class="trace-index" aria-labelledby="trace-title">'
        '<h2 id="trace-title">Change one number</h2>'
        '<p>Try any of these in your browser. The math runs locally, with no GPU or setup.</p>'
        '<div class="trace-links">'
        '<a href="#try-rmsnorm-reduce"><small>RMSNorm</small>Can one warp miss the 4?</a>'
        '<a href="#try-lane-grid"><small>CuTe layouts</small>Which four cells belong to lane 13?</a>'
        '<a href="#try-gemm-start"><small>GEMM</small>Where did the 14 go?</a>'
        '<a href="#try-gemm-swizzle"><small>Shared memory</small>Why do eight rows hit one bank group?</a>'
        '<a href="#try-fa4-start"><small>Attention</small>Can a future score of 32 win?</a>'
        '</div></section>', "index.html")
    map_blocks = []
    for pid, plabel, plist in part_groups:
        pm = parts_by_id.get(pid)
        if pm:
            head_left = '<a class="part-block-title" href="%s"><span class="part-roman">%s</span>%s</a>' % (
                pm["file"], htmlmod.escape(pm["roman"]), htmlmod.escape(pm["title"])
            )
            head_right = ""
            lead_p = '<p class="part-block-lead">%s</p>' % htmlmod.escape(pm["lead"])
        else:
            head_left = '<span class="part-block-title"><span class="part-roman">Backmatter</span>Appendices &amp; Workbook</span>'
            head_right = '<span class="part-badge">Appendices A&ndash;C</span>'
            lead_p = '<p class="part-block-lead">Look up a formula, find its source or work through a problem by hand.</p>'
        ch_rows = []
        for p in plist:
            sec_lis = "".join('<li><a href="%s#%s">%s</a></li>' % (p["file"], sid2, htmlmod.escape(tt)) for sid2, tt in p["subs"])
            sec_det = (
                '<details class="map-secs"><summary>%d sections</summary><ul>%s</ul></details>'
                % (len(p["subs"]), sec_lis)
            ) if p["subs"] else ""
            ch_rows.append(
                '<li class="map-chapter">'
                '<div class="map-ch-row">'
                '<a class="map-ch-link" href="%s"><span class="map-ch-num">%s</span><span>%s</span></a>'
                '%s'
                '</div>'
                '<p class="map-ch-summary">%s</p>'
                '%s'
                '</li>' % (
                    p["file"],
                    htmlmod.escape(p["badge"]),
                    htmlmod.escape(p["short"]),
                    ('<a class="part-badge" href="%s#recall-%s">Self-check</a>' %
                     (p["file"], p["badge"])) if pm else "",
                    htmlmod.escape(p["summary"]),
                    sec_det,
                )
            )
        map_blocks.append(
            '<div class="part-block" id="map-%s">'
            '<div class="part-block-head">%s%s</div>'
            '%s'
            '<ol class="map-chapters">%s</ol>'
            '</div>' % (pid, head_left, head_right, lead_p, "".join(ch_rows))
        )
    index_pager = pager_html("index.html", None, (start_url, "Two tokens through one head"))
    index_inner = (
        hero_html +
        orient_html +
        path_html +
        '<section class="curriculum-map" id="curriculum-map">'
        '<h2>Chapter reference</h2>' +
        "".join(map_blocks) +
        '</section>' +
        index_pager
    )
    open(os.path.join(HTMLDIR, "index.html"), "w", encoding="utf-8").write(
        page("index.html", "Modern GPU Programming — CuTe Python & Blackwell B300", index_inner, sidebar_chrome("index.html"))
    )
    print("html: %d pages (%d chapters/appendices, %d part pages, 2 indexes)" % (len(pages) + len(parts_meta) + 2, len(pages), len(parts_meta)))


# Keep public chapter URLs already used in links and citations working.
LEGACY_CHAPTERS = (
    ("ch04_gemm_optimization_ladder.html", "ch04", "ch04:lab", "GEMM Tiling and Tensor Core Optimization"),
    ("ch07_hopper_tma_mbarrier_pipeline.html", "ch07", "ch07:lab", "Hopper pipeline simulator"),
    ("ch13_cute_dsl_python.html", "ch13", "", "CuTe DSL Compilation and PyTorch Integration"),
)


def write_legacy_chapter_redirects():
    chapter_dir = os.path.join(HTMLDIR, "chapters")
    pages = {
        chapter_semantic_id(tex): os.path.splitext(os.path.basename(tex))[0] + ".html"
        for tex in sources() if re.fullmatch(r"ch\d\d\.md", os.path.basename(tex))
    }
    for old_name, semantic_id, anchor, title in LEGACY_CHAPTERS:
        new_name = pages.get(semantic_id)
        if new_name is None or not os.path.isfile(os.path.join(chapter_dir, new_name)):
            err("html: missing redirect target for " + old_name)
            continue
        if anchor:
            with open(os.path.join(chapter_dir, new_name), encoding="utf-8") as fh:
                if f'id="{anchor}"' not in fh.read():
                    err("html: missing redirect anchor " + anchor + " for " + old_name)
                    continue
        target = htmlmod.escape(new_name + ("#" + anchor if anchor else ""), quote=True)
        title = htmlmod.escape(title)
        with open(os.path.join(chapter_dir, old_name), "w", encoding="utf-8") as fh:
            fh.write(f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="0; url={target}">
  <link rel="canonical" href="{new_name}">
  <title>{title} | Modern GPU Programming</title>
</head>
<body>
  <p>This chapter moved. <a href="{target}">Continue to {title}</a>.</p>
</body>
</html>
""")


def check_listings(htmldir, page, text):
    """Every implementation should open in place, including in the offline book."""
    with open(os.path.join(ROOT, page[:-5] + ".md"), encoding="utf-8") as f:
        expected = len(re.findall(r'^`{3,} *\{[^}\n]*\.full-code\b|^:{3,} *\{\.lab-source\b', f.read(), re.M))
    panels = re.findall(r'<details class="implementation"([^>]*)>(.*?)</details>', text, re.S)
    if len(panels) != expected:
        err(f"html: {page} has {len(panels)} of {expected} implementations")
    for attrs, panel in panels:
        code = re.search(r'<pre\b[^>]*><code\b[^>]*>(.*?)</code>', panel, re.S)
        if not code or '<summary>' not in panel or ' open' in attrs:
            err("html: malformed code listing in " + page)
            continue
        source = re.search(r'href="\.\./web/listings/(labs/[\w./-]+)\.txt" download="([^"]+)"', panel)
        if not source:
            if 'data-lines' in attrs or 'download=' in panel:
                err("html: missing lab download in " + page)
            continue
        name, filename = source.groups()
        if os.path.basename(name) != filename or '..' in name:
            err("html: incorrect download name in " + page)
            continue
        with open(os.path.join(ROOT, name), 'rb') as lab:
            data = lab.read()
        with open(os.path.join(htmldir, 'web', 'listings', name + '.txt'), 'rb') as copy:
            if data != copy.read():
                err("html: stale download for " + name)
        location = re.search(r'data-lines="(\d+)-(\d+)"', attrs)
        if location:
            first, last = map(int, location.groups())
            selected = data.decode('utf-8').splitlines()[first - 1:last]
            shown = htmlmod.unescape(re.sub(r'<[^>]+>', '', code.group(1)))
            if shown != "\n".join(selected):
                err(f"html: {page} differs from {name} lines {first}-{last}")


def check_html(htmldir):
    """every page exists; no page over 1 MB; every link and asset resolves (file and #anchor); lab scripts parse"""
    ch_pages = ["chapters/" + os.path.basename(p)[:-3] + ".html" for p in sources() if re.match(r"ch\d\d\.md$", os.path.basename(p))]
    short = json.load(open(os.path.join(ROOT, "html", "short-titles.json"), encoding="utf-8"))
    part_pages = [pm["file"] for pm in short.get("_parts", [])]
    expected = ["index.html", "visuals.html"] + part_pages + ch_pages + sorted(APP_FILES.values())
    ids, texts = {}, {}
    for f in expected:
        p = os.path.join(htmldir, f)
        if not os.path.exists(p):
            err("html: missing page " + f)
            continue
        if os.path.getsize(p) > 1100000:
            err("html: page over 1 MB: %s (%d bytes)" % (f, os.path.getsize(p)))
        texts[f] = open(p, encoding="utf-8").read()
        ids[f] = set(re.findall(r'\bid="([^"]+)"', texts[f]))
    stubs = stub_prefixes()
    for f, t in texts.items():
        base = os.path.dirname(os.path.join(htmldir, f))
        for h in set(re.findall(r'(?:href|src)="((?!https?:|mailto:|data:)[^"]*)"', t)):
            path, _, frag = h.partition("#")
            if path == "":
                if frag and frag not in ids[f]:
                    (warn if label_in_stub(frag, stubs) else err)("html: broken link %s#%s" % (f, frag))
                continue
            target = os.path.normpath(os.path.join(base, path))
            if not os.path.exists(target):
                err("html: missing file %s (from %s)" % (h, f))
                continue
            key = os.path.relpath(target, htmldir)
            if frag and key in ids and frag not in ids[key]:
                err("html: broken link %s -> %s#%s" % (f, key, frag))
    for f, t in texts.items():
        if f.startswith("chapters/"):
            check_listings(htmldir, f, t)
            m = re.search(r'<li class="current"><details open>.*?</details>', t, re.S)
            if not m or '<li><a href="#' not in m.group(0):
                err("html: sidebar of %s has no section list for the current chapter" % f)
            # Every chapter refentry must resolve to an anchored card on references.html
            for rm in REFENTRY_RE.finditer(t):
                if 'class="ref-lib-link"' not in rm.group(1):
                    err("html: chapter refentry in %s does not resolve to references.html" % f)
    for f, t in texts.items():
        sb = re.search(r'<aside class="sidebar".*?</aside>', t, re.S)
        for m in re.finditer(r'<li(?: class="current")?>(?:<details open><summary>)?<a href="[^"#][^"]*">(.*?)</a>', sb.group(0) if sb else ""):
            txt = re.sub(r"<[^>]+>", " ", m.group(1)).strip()
            if len(re.sub(r"\s+", " ", txt)) > 60:
                err("html: sidebar entry over 60 characters in %s: %s" % (f, txt))
    css = open(os.path.join(htmldir, "book.css"), encoding="utf-8").read()
    if not re.search(r"main\.book[^{]*\{[^}]*grid-template-columns:\s*minmax\(\d+px,\s*1fr\)\s+minmax\(0,\s*var\(--content-max\)\)\s+minmax\(\d+px,\s*1fr\)", css):
        err("html: main.book must be centred (grid-template-columns minmax(..,1fr) minmax(0,var(--content-max)) minmax(..,1fr)) in book.css")
    if "--content-max: 1344px" not in css:
        err("html: --content-max: 1344px missing in book.css (LATEX-CONVENTIONS item 21)")
    if not re.search(r"div\.objectives\s+ul[^{]*\{[^}]*grid-template-columns:\s*1fr", css):
        err("html: div.objectives ul must be single-column (grid-template-columns: 1fr) in book.css (LATEX-CONVENTIONS item 20)")
    if not re.search(r"div\.refcards[^{]*\{[^}]*grid-template-columns:\s*1fr", css):
        err("html: div.refcards must be single-column (grid-template-columns: 1fr) in book.css (LATEX-CONVENTIONS item 21)")
    if not re.search(r"\bth\s*\{[^}]*white-space:\s*normal", css):
        err("html: th { white-space: normal; } missing in book.css (LATEX-CONVENTIONS item 21)")
    node = shutil.which("node")
    labs = sorted(glob.glob(os.path.join(htmldir, "web", "*.html")) + glob.glob(os.path.join(htmldir, "web", "*.js")))
    for p in labs:
        if not node:
            warn("html: node not found, lab scripts not parsed")
            break
        src = open(p, encoding="utf-8").read()
        chunks = [src] if p.endswith(".js") else [m.group(2) for m in re.finditer(r"<script\b([^>]*)>(.*?)</script>", src, re.S) if "src=" not in m.group(1) and m.group(2).strip()]
        for c in chunks:
            tmp = os.path.join(DIST, "lab-check.js")
            open(tmp, "w", encoding="utf-8").write(c)
            r = run([node, "--check", tmp])
            if r.returncode:
                err("html: lab script does not parse: %s: %s" % (os.path.basename(p), r.stderr[:200]))
    print("html check: %d pages, %d lab files" % (len(texts), len(labs)))


def check_labs():
    """scripts/check_labs.py: no fixed-height or scrolling iframe; every lab at 1280 and 390 px has no inner scrollbar,
    nothing clipped, no console error.  Needs python playwright + Chromium: LABCHECK_PY=/path/to/python selects an
    interpreter that has it (default: this one); without it only the static part runs and a warning is printed."""
    py = os.environ.get("LABCHECK_PY", sys.executable)
    r = run([py, "-I", "scripts/check_labs.py", HTMLDIR])
    if r.returncode == 1 and "failure(s)" not in r.stdout:       # the browser died (not a lab failure): once more
        r = run([py, "-I", "scripts/check_labs.py", HTMLDIR])
    print(r.stdout[-3000:], r.stderr[-1000:])
    if r.returncode == 2:
        warn("lab browser check not run (python playwright / Chromium not available; set LABCHECK_PY): only the static iframe check ran")
    elif r.returncode:
        err("lab check failed:\n" + "\n".join(l for l in r.stdout.splitlines() if l.startswith("FAIL"))[:3000])


def build_chapter(num, strict):
    num = "%02d" % int(num)
    chap = os.path.join("dist", "print", "chapters", "ch%s.tex" % num)
    chap_abs = os.path.join(ROOT, chap)
    if not os.path.exists(chap_abs):
        err("no such chapter file " + chap)
        return
    sem = chapter_semantic_id(os.path.join(ROOT, "chapters", "ch%s.md" % num))
    ext = other_chapter_labels(chap_abs)
    wrapper = os.path.join(ROOT, "standalone-ch%s.tex" % num)
    with open(wrapper, "w") as f:
        f.write("\\documentclass[11pt,openany,twoside]{book}\n\\input{preamble}\n\\begin{document}\n"
                "\\setcounter{chapter}{%d}\n\\input{%s}\n\\end{document}\n" % (int(num) - 1, chap[:-4]))
    outdir = os.path.join(DIST, "standalone")
    pages = tectonic(wrapper, outdir, strict, own=sem, final=False, ext_labels=ext)
    os.remove(wrapper)
    print("standalone chapter %s: %s pages -> %s" % (num, pages, os.path.join(outdir, "standalone-ch%s.pdf" % num)))


# T185 / T184: the chapter-top metadata line is retired across all chapters (Rule 22).
CHAPTERMETA_HTML_RE = re.compile(r"Week \d+ ·|About \d+ hours|Lab \+ Quiz")


def check_no_chaptermeta():
    """no \\begin{chaptermeta} in generated chapters; no Week/hours/lab-quiz line in the first 40 lines of a built chapter page"""
    bad = []
    for p in sorted(glob.glob(os.path.join(PRINT, "chapters", "ch*.tex"))):
        with open(p, encoding="utf-8") as fh:
            if "\\begin{chaptermeta}" in fh.read():
                bad.append(os.path.relpath(p, ROOT) + ": \\begin{chaptermeta}")
    if os.path.isdir(os.path.join(HTMLDIR, "chapters")):
        for p in sorted(glob.glob(os.path.join(HTMLDIR, "chapters", "*.html"))):
            with open(p, encoding="utf-8") as fh:
                head = [next(fh, "") for _ in range(40)]
            for i, line in enumerate(head, 1):
                if CHAPTERMETA_HTML_RE.search(line):
                    bad.append("%s:%d: metadata line in first 40 lines" % (os.path.relpath(p, ROOT), i))
    for b in bad:
        err("chaptermeta: " + b)
    if not bad:
        print("chaptermeta check: none in generated chapters or dist/html/chapters")


def check_practice():
    r = run([sys.executable, "-I", "scripts/check_practice.py"])
    print(r.stdout, r.stderr)
    if r.returncode:
        err("check_practice: a practice block has no solution")


LATEX_NATIVE_CHAPTERS = {"ch15", "ch16", "ch17"}  # authored directly in LaTeX (Rule 21; no legacy HTML source)


def check_hierarchy():
    """ch05 hierarchy widget: oracle JSON is current, and the widget's JS gives the oracle's coordinate, offset and cosize (6 x 32 cases)"""
    r = run([sys.executable, "-I", "scripts/ch02_hierarchy_oracle.py", "--check"])
    print(r.stdout, r.stderr)
    if r.returncode:
        err("check_hierarchy: oracle JSON is stale")
    node = shutil.which("node")
    if not node:
        warn("check_hierarchy: node not found, widget test not run")
        return
    r = run([node, "scripts/check_hierarchy.js"])
    print(r.stdout, r.stderr)
    if r.returncode:
        err("check_hierarchy: widget JS differs from the oracle")


def build_check(src):
    check_no_chaptermeta()
    check_hierarchy()
    if shutil.which('node'):
        r = run(['node', 'scripts/check_visuals.cjs'])
        print(r.stdout, r.stderr)
        if r.returncode:
            err('check_visuals failed')
    check_practice()
    r = run([sys.executable, "-I", "scripts/check_macros.py"])
    print(r.stdout, r.stderr)
    if r.returncode:
        err("check_macros failed")
    r = run([sys.executable, "-I", "scripts/check_preservation.py", "--self-test"])
    print(r.stdout, r.stderr)
    if r.returncode:
        err("check_preservation self-test failed")
    if not src:
        warn("no SRC given: the preservation check against the original HTML book is skipped (pass SRC=/path/to/gpu-programming-bible-en)")
        return _check_built_html()
    if not os.path.isdir(src):
        err("SRC not found (%s): the preservation check cannot run; pass --src or SRC=" % src)
        return
    jobs = []
    for source, p in zip(sources(), tex_files()):
        if not re.fullmatch(r"ch\d\d\.md", os.path.basename(source)):
            continue
        sem = chapter_semantic_id(source)
        if sem in LATEX_NATIVE_CHAPTERS:
            continue
        num = sem[2:4]
        cands = glob.glob(os.path.join(src, "chapters", "ch%s_*.html" % num))
        jobs.append((p, cands[0] if cands else os.path.join(src, "chapters", "ch%s_*.html" % num)))
    for name in ("cheatsheet", "references", "exercises"):
        jobs.append((os.path.join(PRINT, "appendices", name + ".tex"), os.path.join(src, name + ".html")))
    for tex, html in jobs:
        if not os.path.exists(html):
            err("source HTML missing: %s (preservation not checked for %s)" % (html, os.path.basename(tex)))
            continue
        r = run([sys.executable, "-I", "scripts/check_preservation.py", html, tex])
        print(r.stdout, r.stderr)
        if r.returncode:
            err("preservation failed for " + os.path.basename(tex))
    _check_built_html()


def _check_built_html():
    if os.path.isdir(HTMLDIR):
        check_html(HTMLDIR)
        check_labs()
    else:
        warn("dist/html not built: html page check skipped (run make html)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=["all", "pdf", "epub", "html", "chapter", "check"])
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--strict", action="store_true", help="stub chapters are errors")
    ap.add_argument("--src", default=os.environ.get("SRC") or None)
    a = ap.parse_args()
    for tool, targets in (("tectonic", ("pdf", "chapter", "all")),
                          ("pandoc", ("html", "epub", "pdf", "chapter", "all", "check"))):
        if a.target in targets and not shutil.which(tool):
            sys.exit("%s not found on PATH or in ~/.local/bin (see README.md)" % tool)
    if a.target in ("all", "pdf", "chapter", "check"):
        from print_book import generate
        generate(sources(), tex_files(), READER)
    if a.strict:
        stubs = [os.path.relpath(p, ROOT) for p in sources() if is_stub(p)]
        if stubs:
            err("stubs remain: " + ", ".join(stubs))
    if a.target in ("pdf", "all"):
        build_pdf(a.strict)
    if a.target in ("epub", "all"):
        build_epub(a.strict)
    if a.target in ("html", "all"):
        build_html(a.strict)
    if a.target == "chapter":
        if not a.arg:
            sys.exit("usage: build_all.py chapter NN")
        build_chapter(a.arg, a.strict)
    if a.target == "check":
        build_check(a.src)
    print("\n%d error(s), %d warning(s)" % (len(ERRORS), len(WARNINGS)))
    sys.exit(1 if ERRORS else 0)


if __name__ == "__main__":
    main()
