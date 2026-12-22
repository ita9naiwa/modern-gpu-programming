-- Pandoc Markdown blocks shared by the web book and EPUB.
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
local kernel_lab
local labs = { ['kernel-rmsnorm'] = 'ch10', ['kernel-matmul'] = 'ch07', ['kernel-fa4'] = 'ch11' }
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
  local c, s, u, f, a, pn, k = 0, 0, 0, 0, 0, 0, 0
  local function cur() return (a > 0) and letter(a) or tostring(c) end
  for _, b in ipairs(doc.blocks) do
    if b.t == 'Header' then
      local unnum = b.classes:includes('unnumbered')
      if b.level == 1 then
        if b.identifier:match('^kernel%-') then
          k = k + 1
          labels[b.identifier] = 'K' .. k
        else
          if b.identifier:match('^app:') then a = a + 1 else c = c + 1 end
          labels[b.identifier] = cur()
        end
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
      Div = function(dv)
        local k = dv.classes[1]
        if k == 'practice' then pn = pn + 1 end
        if dv.identifier ~= '' and k:match('^practice') then
          labels[dv.identifier] = dv.attributes.letter or dv.attributes.number or tostring(pn)
        end
      end })
    end
  end
end

local function heading(h, st)
  local unnum = h.classes:includes('unnumbered')
  if h.level == 1 then
    local label
    kernel_lab = labs[h.identifier]
    if h.identifier:match('^kernel%-') then st.k = st.k + 1; label = 'Kernel ' .. st.k
    elseif h.identifier:match('^app:') then st.a = st.a + 1; label = 'Appendix ' .. letter(st.a)
    else st.c = st.c + 1; label = 'Chapter ' .. st.c end
    st.s, st.u, st.practice = 0, 0, 0
    in_app = h.identifier:match('^app:') ~= nil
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

-- [](#id) prints the target number. Named links keep their prose.
F.Link = function(l)
  -- Preserve a real source link in EPUB and when scripting is disabled.
  local file, line = l.target:match('^#src%-([%w_]+)%-L(%d+)$')
  if file and kernel_lab then
    l.target = 'https://github.com/ita9naiwa/modern-gpu-programming/blob/main/labs/' ..
      kernel_lab .. '/' .. file .. '.py#L' .. line
    return l
  end
  if #l.content == 0 and l.target:sub(1, 1) == '#' then
    local id = l.target:sub(2)
    assert(labels[id], 'No number for ' .. id)
    l.content = { pandoc.Str(labels[id]) }
    return l
  end
end

F.Span = function(sp)
  if sp.classes:includes('br') then return pandoc.LineBreak() end
end

local function escape(s)
  return (s:gsub('&', '&amp;'):gsub('<', '&lt;'):gsub('>', '&gt;'):gsub('"', '&quot;'))
end

-- Keep the excerpt in the reading path. Only the longer companion listing
-- goes in the native disclosure, which works offline without JavaScript.
local function listing(block, summary, code, file, range)
  assert(summary and summary:match('%S'), 'A code disclosure needs a title')
  local _, breaks = code:gsub('\n', '')
  local source = ''
  if file then
    local name = file:match('([^/]+)$')
    source = '<a class="lab-file" href="web/listings/' .. escape(file) ..
      '.txt" download="' .. escape(name) .. '">Download ' .. escape(name) .. '</a>'
  end
  local location = range and (' data-lines="' .. range .. '"') or ''
  local start = '<details class="implementation"' .. location .. '><summary><span>' ..
    escape(unesc(summary)) .. '</span><span class="line-count">' .. (breaks+1) ..
    ' lines</span></summary><div class="code-actions">' .. source .. '</div>'
  return {pandoc.RawBlock('html', start), block, pandoc.RawBlock('html', '</details>')}
end

F.CodeBlock = function(cb)
  local title = cb.attributes['title'] or cb.attributes['caption']
  local full = cb.classes:includes('full-code')
  local summary, file = cb.attributes.summary, cb.attributes.lab
  if full then
    cb.classes = cb.classes:filter(function(c) return c ~= 'full-code' end)
    cb.attributes.summary, cb.attributes.lab = nil, nil
  end
  cb.attributes['language'] = nil
  local block = cb
  if title then
    cb.attributes['title'] = nil
    cb.attributes['caption'] = nil
    if not (is_html and full) or (summary and summary ~= title) then
      if is_html and full and file then
        local suffix = ' (' .. file .. ')'
        if title:sub(-#suffix) == suffix then title = title:sub(1, -#suffix-1) end
      end
      local cap = pandoc.Para({ pandoc.Str(unesc(title)) })
      block = pandoc.Div({ pandoc.Div({ cap }, pandoc.Attr('', { 'code-title' })), cb },
                         pandoc.Attr('', { 'code-block' }))
    end
  end
  if is_html and full then return listing(block, summary or title, cb.text, file) end
  return block
end

-- Extract the actual kernel, including its decorators, from the same checkout
-- as the prose. Keep very long kernels lightweight on phones.
local function lab_source(d)
  local file, range, title = d.attributes.file, d.attributes.lines, d.attributes.title
  assert(#d.content == 0 and title and file and range, 'Expected an empty, titled lab-source')
  assert(file:match('^labs/ch%d%d/[%w_]+%.py$') and not file:find('..', 1, true), 'Bad lab path ' .. file)
  local start, stop = range:match('^(%d+)%-(%d+)$')
  local first, last = tonumber(start), tonumber(stop)
  assert(first and first >= 1 and first <= last, 'Bad source range ' .. range)
  local rows, i = {}, 0
  for line in io.lines(file) do
    i = i + 1
    if i >= first and i <= last then rows[#rows+1] = line end
  end
  assert(#rows == last-first+1 and rows[1]:match('%S') and rows[#rows]:match('%S'),
    'Check the bounds of ' .. file .. ' ' .. range)
  if not is_html then
    local link = 'https://github.com/ita9naiwa/modern-gpu-programming/blob/main/' .. file ..
      '#L' .. start .. '-L' .. stop
    return pandoc.Para({pandoc.Link({pandoc.Str(title)}, link)})
  end
  local code = table.concat(rows, '\n')
  local lang = file:match('%.py$') and 'python' or 'cpp'
  local block
  if #rows > 120 then
    block = pandoc.RawBlock('html', '<pre><code class="' .. lang .. '">' .. escape(code) .. '</code></pre>')
  else
    block = pandoc.CodeBlock(code, pandoc.Attr('', {lang}))
  end
  return listing(block, title, code, file, range)
end

-- The first paragraph of a titled block is its heading. It can include
-- inline math, code, and links without escaping them inside an attribute.
local function take_title(div)
  local blocks = pandoc.List(div.content)
  local title = blocks:remove(1)
  assert(title and title.t == 'Para', 'Missing title for ' .. div.classes[1])
  return title.content, blocks
end

local function div_with(class, blocks) return pandoc.Div(blocks, pandoc.Attr('', { class })) end

local quiz_letters = 'abcdefghij'

F.Div = function(d)
  local cls = d.classes[1]
  if cls == 'lab-source' then return lab_source(d) end
  if cls == 'tablewrap' and d.attributes.widths then
    local tbl = d.content[1]
    local specs = tbl.colspecs
    local i = 0
    for w in d.attributes.widths:gmatch('%d+') do
      i = i + 1
      if tonumber(w) > 0 then specs[i][2] = tonumber(w) / 100 end
    end
    assert(#specs == i, 'Column width count differs from table')
    tbl.colspecs = specs
    d.content[1] = tbl
    return d
  end
  if cls == 'checkpoint' or cls == 'revisit' then
    local title, blocks = take_title(d)
    blocks:insert(1, div_with('prompt-title', { pandoc.Para({ pandoc.Strong(title) }) }))
    return pandoc.Div(blocks, pandoc.Attr(d.identifier, { cls }))
  end
  if cls == 'callout' or cls == 'workedexample' then
    local title, blocks = take_title(d)
    local kind = (cls == 'workedexample') and 'tip' or callout_kind(plain(title))
    if cls == 'workedexample' then
      title = pandoc.List({ pandoc.Str('Worked example: ') }) .. pandoc.List(title)
    end
    blocks:insert(1, div_with('callout-title', { pandoc.Para({ pandoc.Strong(title) }) }))
    return pandoc.Div(blocks, pandoc.Attr('', { cls, 'callout-' .. kind }))
  elseif cls == 'practicelabel' then
    local title, blocks = take_title(d)
    blocks:insert(1, div_with('practice-title', { pandoc.Para({ pandoc.Strong(title) }) }))
    return pandoc.Div(blocks, pandoc.Attr('', { 'practice' }))
  elseif cls == 'practice' or cls == 'practiceletter' then
    local title, blocks = take_title(d)
    local letter = nil
    if cls == 'practiceletter' then letter = d.attributes.letter else practice_n = practice_n + 1 end
    local nstar = tonumber(d.attributes.stars) or 1
    local inline = (cls == 'practice') and not end_sec
    local head = pandoc.List({ pandoc.Strong({ pandoc.Str((inline and 'Quick Drill ' or 'Practice ') .. (letter or d.attributes.number or practice_n) .. ' · ' .. string.rep('★', nstar)) }),
                               pandoc.Space() }) .. pandoc.List(title)
    blocks:insert(1, div_with('practice-title', { pandoc.Para(head) }))
    return pandoc.Div(blocks, pandoc.Attr(d.identifier, inline and { 'practice', 'quickdrill' } or { 'practice' }))
  elseif cls == 'solution' then
    -- collapsed by default, no JS: <details><summary>Solution</summary>...</details> (HTML and EPUB)
    local b = pandoc.List(d.content)
    b:insert(1, pandoc.RawBlock('html', '<details class="solution"><summary>Solution</summary>'))
    b:insert(pandoc.RawBlock('html', '</details>'))
    return b
  elseif cls == 'quiz' then
    local title, blocks = take_title(d)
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
        -- Keep the answer and rationale out of the summary. Native details
        -- works offline, including when scripting is disabled.
        assert(first.t == 'Para' and #b.content == 2, 'Each choice needs one rationale')
        local kind = ok and 'correct' or 'wrong'
        local label = pandoc.List(first.content)
        label:insert(1, pandoc.RawInline('html', '<summary>'))
        label:insert(pandoc.RawInline('html', '</summary>'))
        blocks[i] = pandoc.Div({
          pandoc.RawBlock('html', '<details class="quiz-option ' .. kind .. '">'),
          pandoc.Plain(label), last, pandoc.RawBlock('html', '</details>')
        }, pandoc.Attr('', { 'quiz-choice' }))
      end
    end
    blocks:insert(1, div_with('quiz-q', { pandoc.Para({ pandoc.Strong(title) }) }))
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
  local st = { c = 0, k = 0, s = 0, u = 0, a = 0, practice = 0 }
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
  local result = pandoc.Pandoc(out, doc.meta)
  if is_html then
    -- Keep wide pipe tables scrollable even when the author omitted column widths.
    result = result:walk {
      traverse = 'topdown',
      Div = function(d)
        if d.classes:includes('tablewrap') then return d, false end
      end,
      Table = function(t) return div_with('tablewrap', { t }), false end,
    }
  end
  return result
end
