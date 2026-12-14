// Exercise every chapter's interactive examples without a DOM or dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const manifest = require('../web/manifest.json');
const print = require('../figures/manifest.json');
require('../web/visuals/draw.js');
const {figures, render} = GPUFigures;

const combinations = controls => controls.reduce((prev, c) => {
  const choices = c.options ? c.options.map((_,i) => i)
    : Array.from({length: 1+Math.floor((c.max-c.min)/(c.step || 1))}, (_,i) => c.min+i*(c.step || 1));
  assert(choices.includes(c.initial), 'Initial state outside control range: '+c.label);
  return prev.flatMap(values => choices.map(v => [...values,v]));
}, [[]]);

let states = 0;
for (const [id, entry] of Object.entries(manifest)) {
  if (entry.type !== 'visual') continue;
  require(path.join(root, entry.file));
  const spec = figures.get(id);
  assert(spec && spec.title && spec.height > 0, 'Missing visual: '+id);
  assert.equal(entry.title, spec.title, 'Stale index title: '+id);
  assert.equal(print[id].caption, spec.printCaption, 'Stale caption: '+id);
  const source = fs.readFileSync(path.join(root, print[id].source.file), 'utf8');
  const images = Array.from(source.matchAll(/\]\(figures\/([\w.-]+)\.png\)(?:\{#([\w.-]+)\})?/g));
  const at = images.findIndex(m => m[1] === id);
  assert.equal(images.filter(m => m[1] === id).length, 1, 'Expected a single insertion: '+id);
  assert(!images[at][2], 'Interactive example must be unnumbered: '+id);
  if (spec.full) {
    const next = images[at+1];
    assert(next && next[1] === spec.full && next[2] === spec.full, 'Reference diagram moved: '+id);
    const gap = source.slice(images[at].index + images[at][0].length, next.index);
    assert(/^\s*!\[(?:(?!\n\n)[\s\S])*$/.test(gap), 'Text before reference diagram: '+id);
  }
  for (const ext of ['png','pdf']) {
    assert(fs.statSync(path.join(root,print[id].static[ext])).size>0, 'Missing snapshot: '+id);
  }
  const count = spec.steps?.length || 1;
  assert((spec.printStep || 0)<count);
  assert(spec.controls.length || count>1);
  const inputs = combinations(spec.controls);
  for (let step=0; step<count; step++) {
    for (const values of inputs) {
      const {markup, note} = render(spec, values, step);
      assert(note && markup.includes('<text'), 'Missing explanation: '+id);
      assert(!/NaN|Infinity|undefined|<script|<foreignObject/.test(markup+note), id+' '+values);
      states++;
    }
  }
  const data = fs.readFileSync(path.join(root,print[id].static.png));
  assert.equal(data.readUInt32BE(16), 1280, 'Unexpected PNG width: '+id);
  assert.equal(data.readUInt32BE(20), spec.height * 2, 'Unexpected PNG height: '+id);
}
console.log('Interactive figures:',figures.size,'input states:',states);
