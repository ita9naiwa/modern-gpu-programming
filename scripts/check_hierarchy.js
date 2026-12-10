// check_hierarchy.js -- the widget's JS must reproduce labs/ch05_hierarchy_oracle.json for all 6 x 32 cases:
// m, n, natural coordinate, offset, and cosize per layout.   usage: node scripts/check_hierarchy.js
const fs = require('fs'), path = require('path'), vm = require('vm');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'web', 'ch05-hierarchy-lab.html'), 'utf8');
const m = html.match(/\/\* PURE-BEGIN[^*]*\*\/([\s\S]*?)\/\* PURE-END \*\//);
if (!m) { console.error('FAIL: PURE-BEGIN/PURE-END block not found in web/ch05-hierarchy-lab.html'); process.exit(1); }
const ctx = {}; vm.createContext(ctx); vm.runInContext(m[1] + '\nthis.L = H5_LAYOUTS; this.ev = h5Eval; this.cos = h5Cosize; this.sz = h5Size; this.str = h5Str;', ctx);
const oracle = JSON.parse(fs.readFileSync(path.join(root, 'labs', 'ch05_hierarchy_oracle.json'), 'utf8'));
let fails = 0, cases = 0;
if (ctx.L.length !== 6 || oracle.layouts.length !== 6) { console.error('FAIL: expected 6 layouts'); fails++; }
oracle.layouts.forEach((o, k) => {
  const L = ctx.L[k];
  if (L.name !== o.name) { console.error('FAIL name', k, L.name, o.name); fails++; }
  if (JSON.stringify(L.shape) !== JSON.stringify(o.shape) || JSON.stringify(L.stride) !== JSON.stringify(o.stride)) { console.error('FAIL shape/stride', o.name); fails++; }
  if (ctx.cos(L) !== o.cosize) { console.error('FAIL cosize', o.name, ctx.cos(L), o.cosize); fails++; }
  if (ctx.sz(L.shape) !== o.size) { console.error('FAIL size', o.name); fails++; }
  o.rows.forEach(r => {
    cases++;
    const g = ctx.ev(L, r.i);
    if (g.m !== r.m || g.n !== r.n || JSON.stringify(g.coord) !== JSON.stringify(r.coord) || g.offset !== r.offset) {
      console.error('FAIL', o.name, 'i=' + r.i, JSON.stringify(g), JSON.stringify(r)); fails++;
    }
  });
});
if (cases !== 192) { console.error('FAIL: ' + cases + ' cases, expected 192'); fails++; }
console.log('check_hierarchy: ' + cases + ' cases, ' + oracle.layouts.length + ' layouts, ' + (fails ? fails + ' FAILURE(S)' : 'all match the oracle (coordinate, offset, cosize)'));
process.exit(fails ? 1 : 0);
