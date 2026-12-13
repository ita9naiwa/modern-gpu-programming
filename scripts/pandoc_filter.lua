-- pandoc_filter.lua -- gives the book's environments and macros their HTML / EPUB form.
-- Used by scripts/build_all.py for both targets (FORMAT = html5 or epub3).
-- Environments arrive as Div(class = environment name) because pandoc does not know them
-- (see html/pandoc-macros.tex for the commands). Do not hack chapters: extend this file.

local chapter, section, sub, practice_n, fig_n = 0, 0, 0, 0, 0
local appendix_n = 0
local in_app = false
local end_sec = false      -- true inside the chapter-end "Practice problems" section and in appendices (set by heading())
local labels = {}            -- id -> number string used by \ref
local manifest = nil
local is_html = FORMAT:match('^html') ~= nil

local function read_manifest()
  local f = io.open('web/manifest.json', 'r')
  if not f then return {} end
  local s = f:read('*a'); f:close()
  local ok, t = pcall(pandoc.json.decode, s)
  if ok and type(t) == 'table' then return t end
  return {}
end
manifest = read_manifest()

-- colour kind of each callout (info, tip, warn, danger, deep): the native edition's choice, see scripts/callout_kinds.py
local kinds = {}
do
  local f = io.open('html/callout-kinds.json', 'r')
  if f then
    local ok, t = pcall(pandoc.json.decode, f:read('*a'))
    f:close()
    if ok and type(t) == 'table' then kinds = t end
  end
end
local cur_ch = 0
local function norm_title(t) return (t:lower():gsub('[^a-z0-9]+', ' '):gsub('^ +', ''):gsub(' +$', '')) end
local function callout_kind(title)
  local n = norm_title(title)
  local k = kinds[string.format('ch%02d|%s', cur_ch, n)] or kinds[n]
  if k then return k end
  if n:find('danger') or n:find('hang') or n:find('silent') or n:find('undefined behavio')
     or n:find('deadlock') or n:find('data race') or n:find('race condition') or n:find('out of bounds') then return 'danger' end
  if n:find('trap') or n:find('warning') or n:find('pitfall') or n:find('mistake') or n:find('misconception')
     or n:find('common') or n:find('accident') or n:find('wrong') or n:find('careful')
     or n:find('caution') or n:find('gotcha') or n:find('calculation model') then return 'warn' end
  if n:find('deep dive') or n:find('history') or n:find('bridge') or n:find('under the hood')
     or n:find('hardware note') or n:find('synthesis') then return 'deep' end
  if n:find('analogy') or n:find('mental model') or n:find('tip') or n:find('habit') or n:find('prerequisite')
     or n:find('builds on') or n:find('assumes') or n:find('worked example') or n:find('field note')
     or n:find('quick ') or n:find('checklist') or n:find('rule of thumb') then return 'tip' end
  return 'info'
end

local function unesc(s)
  return (s:gsub('\\([_&%%#{}$])', '%1'))
end

local function letter(n) return string.char(string.byte('A') + n - 1) end

local function plain(inlines) return pandoc.utils.stringify(inlines) end

-- numbering is done by walking the TOP-LEVEL blocks in document order (headers are top-level).
local function number_pass(doc)
  local c, s, u, f, a, pn = 0, 0, 0, 0, 0, 0
  local function cur() return (a > 0) and letter(a) or tostring(c) end
  for _, b in ipairs(doc.blocks) do
    if b.t == 'Header' then
      local unnum = b.classes:includes('unnumbered')
      if b.level == 1 then
        if b.identifier:match('^app:') then a = a + 1 else c = c + 1 end
        labels[b.identifier] = cur()
        s, u, f, pn = 0, 0, 0, 0
      elseif b.level == 2 and not unnum then
        s = s + 1; u = 0; labels[b.identifier] = tostring(s)
      elseif b.level == 3 and not unnum then
        u = u + 1; labels[b.identifier] = s .. '.' .. u
      end
    else
      pandoc.Pandoc({ b }):walk({ Figure = function(fg)
        if fg.identifier ~= '' then f = f + 1; labels[fg.identifier] = tostring(f) end
      end,
      -- \label inside a practice block: \ref prints the block's number (same count as F.Div below, document order per chapter)
      Div = function(dv)
        local k = dv.classes[1]
        if k == 'practice' or k == 'practicelabel' then pn = pn + 1 end
        if k == 'practice' or k == 'practicelabel' or k == 'practiceletter' then
          local num = tostring(pn)
          if k == 'practiceletter' then num = nil end
          dv:walk({ Span = function(sp)
            if sp.identifier ~= '' and num then labels[sp.identifier] = num end
          end })
        end
      end })
    end
  end
end

local function heading(h, st)
  local unnum = h.classes:includes('unnumbered')
  if h.level == 1 then
    local label
    if h.identifier:match('^app:') then st.a = st.a + 1; label = 'Appendix ' .. letter(st.a)
    else st.c = st.c + 1; label = 'Chapter ' .. st.c end
    st.s, st.u, st.practice = 0, 0, 0
    in_app = in_app or h.identifier:match('^app:') ~= nil
    end_sec = in_app
    h.content = { pandoc.Span({ pandoc.Str(label) }, pandoc.Attr('', { 'chapter-number' })), pandoc.Space(),
                  pandoc.Span(h.content, pandoc.Attr('', { 'chapter-title' })) }
  elseif h.level == 2 and not unnum then
    st.s = st.s + 1; st.u = 0
    end_sec = in_app or plain(h.content):lower() == 'practice problems'
    h.content:insert(1, pandoc.Space()); h.content:insert(1, pandoc.Str(st.s .. '.'))
  elseif h.level == 2 then
    end_sec = in_app or plain(h.content):lower() == 'practice problems'
  elseif h.level == 3 and not unnum then
    st.u = st.u + 1
    h.content:insert(1, pandoc.Space()); h.content:insert(1, pandoc.Str(st.s .. '.' .. st.u))
  end
  return h
end

local F = {}
-- Pandoc's MathML writer needs an explicit argument for roman math labels.
F.Math = function(m)
  if is_html then
    m.text = m.text:gsub('{\\rm%s+(%a+)}', '{\\mathrm{%1}}')
    return m
  end
end

-- \ref{x} arrives as Link with reference-type=ref: replace "[x]" by the number computed in number_pass
F.Link = function(l)
  if l.attributes['reference-type'] == 'ref' then
    local id = l.attributes['reference'] or (l.target:gsub('^#', ''))
    if labels[id] then l.content = { pandoc.Str(labels[id]) } end
    return l
  end
end

F.CodeBlock = function(cb)
  local title = cb.attributes['title'] or cb.attributes['caption']
  cb.attributes['language'] = nil
  if title then
    cb.attributes['title'] = nil
    cb.attributes['caption'] = nil
    local cap = pandoc.Para({ pandoc.Str(unesc(title)) })
    return pandoc.Div({ pandoc.Div({ cap }, pandoc.Attr('', { 'code-title' })), cb },
                      pandoc.Attr('', { 'code-block' }))
  end
end

local function take_spans(div)
  -- leading Span arguments of an environment: \begin{env}{a}{b}
  local first = div.content[1]
  local spans = {}
  if first and first.t == 'Para' then
    local rest = pandoc.List()
    local i = 1
    while first.content[i] and first.content[i].t == 'Span' and #first.content[i].classes == 0 and first.content[i].identifier == '' do
      spans[#spans + 1] = first.content[i].content
      i = i + 1
    end
    if first.content[i] and first.content[i].t == 'SoftBreak' then i = i + 1 end
    for j = i, #first.content do rest:insert(first.content[j]) end
    local blocks = pandoc.List(div.content)
    if #rest == 0 then blocks:remove(1) else blocks[1] = pandoc.Para(rest) end
    return spans, blocks
  end
  return spans, pandoc.List(div.content)
end

local function div_with(class, blocks) return pandoc.Div(blocks, pandoc.Attr('', { class })) end

local quiz_letters = 'abcdefghij'

F.Div = function(d)
  local cls = d.classes[1]
  if cls == 'callout' or cls == 'workedexample' then
    local spans, blocks = take_spans(d)
    local title = spans[1] or {}
    if cls == 'workedexample' then
      title = pandoc.List({ pandoc.Str('Worked example: ') }) .. pandoc.List(title)
    end
    blocks:insert(1, div_with('callout-title', { pandoc.Para({ pandoc.Strong(title) }) }))
    local kind = (cls == 'workedexample') and 'tip' or callout_kind(plain(spans[1] or {}))
    return pandoc.Div(blocks, pandoc.Attr('', { cls, 'callout-' .. kind }))
  elseif cls == 'practicelabel' then
    local spans, blocks = take_spans(d)
    practice_n = practice_n + 1  -- HTML/EPUB keep their running count (this edition's numbering of the real problems is unchanged); only the print is dropped
    blocks:insert(1, div_with('practice-title', { pandoc.Para({ pandoc.Strong(spans[1] or {}) }) }))
    return pandoc.Div(blocks, pandoc.Attr('', { 'practice' }))
  elseif cls == 'practice' or cls == 'practiceletter' then
    local spans, blocks = take_spans(d)
    local letter = nil
    if cls == 'practiceletter' then letter = plain(table.remove(spans, 1) or {}) else practice_n = practice_n + 1 end
    local nstar = tonumber(plain(spans[1] or {})) or 1
    local inline = (cls == 'practice') and not end_sec
    local head = pandoc.List({ pandoc.Strong({ pandoc.Str((inline and 'Quick Drill ' or 'Practice ') .. (letter or practice_n) .. ' · ' .. string.rep('★', nstar)) }),
                               pandoc.Space() }) .. pandoc.List(spans[2] or {})
    blocks:insert(1, div_with('practice-title', { pandoc.Para(head) }))
    return pandoc.Div(blocks, pandoc.Attr('', inline and { 'practice', 'quickdrill' } or { 'practice' }))
  elseif cls == 'solution' then
    -- collapsed by default, no JS: <details><summary>Solution</summary>...</details> (HTML and EPUB)
    local b = pandoc.List(d.content)
    b:insert(1, pandoc.RawBlock('html', '<details class="solution"><summary>Solution</summary>'))
    b:insert(pandoc.RawBlock('html', '</details>'))
    return b
  elseif cls == 'quiz' then
    local spans, blocks = take_spans(d)
    local n = 0
    for i, b in ipairs(blocks) do
      if b.t == 'Div' and (b.classes[1] == 'quizcorrect' or b.classes[1] == 'quizwrong') then
        n = n + 1
        local ok = b.classes[1] == 'quizcorrect'
        local first = b.content[1]
        local lab = pandoc.Str('(' .. quiz_letters:sub(n, n) .. ')')
        if first and first.t == 'Para' then
          first.content:insert(1, pandoc.Space()); first.content:insert(1, lab)
        end
        local last = b.content[#b.content]
        if last and last.t == 'Para' then
          local w = last.content[1]
          if ok and w and w.t == 'Str' and w.text:match('^Correct[.:]?$') then
            -- the source already says "Correct." / "Correct:": style that word, do not print it twice
            last.content[1] = pandoc.Emph({ w })
          else
            last.content:insert(1, pandoc.Space())
            last.content:insert(1, pandoc.Emph({ pandoc.Str(ok and 'Correct.' or 'Not correct.') }))
          end
        end
        blocks[i] = pandoc.Div(b.content, pandoc.Attr('', { 'quiz-option', ok and 'correct' or 'wrong' }))
      end
    end
    blocks:insert(1, div_with('quiz-q', { pandoc.Para({ pandoc.Strong(spans[1] or {}) }) }))
    return pandoc.Div(blocks, pandoc.Attr('', { 'quiz' }))
  elseif cls == 'tablewrap' then
    return d
  end
end

F.Figure = function(fg)
  local id = fg.identifier
  local num = labels[id] or '?'
  local entry = manifest[id]
  local eid = id
  if id == '' and not entry then
    -- \dualfigureunnumbered: no label; the manifest entry is named by the image file (figures/<id>.png)
    for _, b in ipairs(fg.content) do
      if b.t == 'Plain' or b.t == 'Para' then
        for _, i in ipairs(b.content) do
          if i.t == 'Image' then
            local base = i.src:match('([^/]+)%.png$')
            if base and manifest[base] then entry = manifest[base]; eid = base end
          end
        end
      end
    end
  end
  -- a second static float of a figure whose animation is already shown (web/manifest.json type 'static-only'): HTML omits it
  if is_html and entry and entry.type == 'static-only' then return {} end
  local cap = pandoc.List(fg.caption.long[1] and fg.caption.long[1].content or {})
  if id ~= '' then
    cap:insert(1, pandoc.Space())
    cap:insert(1, pandoc.Strong({ pandoc.Str('Figure ' .. num .. '.') }))
  end
  local alt = plain(fg.caption.long[1] and fg.caption.long[1].content or {})
  alt = alt:gsub('\\texttt(%b{})', function(m) return m:sub(2, -2) end)
           :gsub('\\text(%b{})', function(m) return m:sub(2, -2) end)
           :gsub('\\mathrm(%b{})', function(m) return m:sub(2, -2) end)
           :gsub('\\oplus', '⊕'):gsub('\\times', '×'):gsub('\\cdot', '·')
           :gsub('\\bmod', 'mod'):gsub('\\rightarrow', '→'):gsub('\\to', '→')
           :gsub('\\leftarrow', '←'):gsub('\\le', '≤'):gsub('\\ge', '≥')
           :gsub('\\approx', '≈'):gsub('\\_', '_'):gsub('[{}]', '')
  if (not is_html) and entry and entry.type == 'lab' then
    cap:insert(pandoc.Str(' (static view of the default state; the interactive version is in the HTML edition)'))
  end
  local content
  local color_svg = 'web/color/' .. eid .. '.svg'
  if is_html and entry and entry.type == 'lab' then
    -- an iframe that sizes itself to the lab (html/nav.js + the snippet build_all.py adds to web/*.html):
    -- no height attribute, no style, no scrolling.  The lab keeps the native stylesheet web/book.css.
    content = { pandoc.Plain({ pandoc.RawInline('html',
      '<iframe class="lab-frame" data-lab="' .. eid .. '" src="' .. entry.file .. '" title="' .. alt:gsub('&', '&amp;'):gsub('"', '&quot;'):gsub('<', '&lt;'):gsub('>', '&gt;') ..
      '" scrolling="no"></iframe>') }) }
  elseif is_html and entry and entry.type == 'gif' then
    content = { pandoc.Plain({ pandoc.Image({}, entry.file, '', pandoc.Attr('', {}, { alt = alt })) }) }
  elseif is_html and io.open(color_svg, 'r') then
    -- the native figure in its own colours (scripts/color_svgs.py); the PDF/EPUB keep figures/<id>.png
    content = { pandoc.Plain({ pandoc.Image({}, color_svg, '', pandoc.Attr('', { 'colorfig' }, { alt = alt })) }) }
  else
    content = fg.content
    for _, b in ipairs(content) do
      if b.t == 'Plain' or b.t == 'Para' then
        for _, i in ipairs(b.content) do
          if i.t == 'Image' then i.caption = { pandoc.Str(alt) } end
        end
      end
    end
  end
  local fcls = {}
  if is_html and entry and entry.type == 'lab' then fcls = { 'lab' } end
  -- Keep the unnumbered print figure as a usable fallback without JavaScript.
  if is_html and entry and entry.type == 'visual' then
    id, fcls = eid, { 'visual' }
  end
  return pandoc.Figure(content, { long = { pandoc.Plain(cap) } }, pandoc.Attr(id, fcls, {}))
end

function Pandoc(doc)
  number_pass(doc)
  local st = { c = 0, s = 0, u = 0, a = 0, practice = 0 }
  local out = {}
  local just_opened_app = nil
  for _, b in ipairs(doc.blocks) do
    if b.t == 'Header' then
      if b.level == 2 and b.classes:includes('unnumbered') and just_opened_app then
        local htxt = plain(b.content):lower()
        -- Drop redundant sub-banners immediately beneath Appendix B / C chapter headings
        if (just_opened_app == 'app:references' and htxt:find('^references'))
           or (just_opened_app == 'app:exercises' and htxt:find('^exercises')) then
          just_opened_app = nil
        else
          just_opened_app = nil
          out[#out + 1] = heading(b, st)
        end
      else
        just_opened_app = (b.level == 1 and b.identifier:match('^app:')) and b.identifier or nil
        out[#out + 1] = heading(b, st)
      end
    else
      just_opened_app = nil
      practice_n = st.practice
      cur_ch = st.c
      for _, nb in ipairs(pandoc.Pandoc({ b }, doc.meta):walk(F).blocks) do out[#out + 1] = nb end
      st.practice = practice_n
    end
  end
  return pandoc.Pandoc(out, doc.meta)
end
