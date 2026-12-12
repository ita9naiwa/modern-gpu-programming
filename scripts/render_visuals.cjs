// Run from the repository root with Node + Playwright Chromium. Builds static
// snapshots used by LaTeX, EPUB and no-JS readers. The ordinary book build needs
// neither a browser nor a network connection. Optional arguments are visual IDs.
const {chromium} = require('playwright');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const src = path.join(root, 'web/visuals');
const out = path.join(root, 'figures');
require(path.join(src, 'draw.js'));
const {figures, render, initial} = GPUFigures;

async function main(ids) {
  const browser = await chromium.launch({channel: process.env.PLAYWRIGHT_CHANNEL || undefined});
  try {
    const page = await browser.newPage();
    for (const id of ids) {
      if (!/^c\d\d-[a-z0-9-]+$/.test(id)) throw new Error('Invalid visual ID: ' + id);
      require(path.join(src, id + '.js'));
      const spec = figures.get(id);
      const {markup} = render(spec, initial(spec), spec.printStep || 0);
      await page.setViewportSize({width:640, height:spec.height});
      await page.setContent('<!doctype html><meta charset="utf-8"><style>*{margin:0}svg{display:block;width:640px} @page{size:640px '+spec.height+'px;margin:0}</style>' + markup);
      await page.evaluate(() => document.fonts.ready);
      const bad = await page.locator('svg text').evaluateAll(nodes => nodes.filter(node => {
        const r = node.getBoundingClientRect();
        return r.x < -1 || r.y < -1 || r.right > innerWidth+1 || r.bottom > innerHeight+1;
      }).map(node => node.textContent));
      if (bad.length) throw new Error(id + ' clipped labels: ' + bad.join(', '));
      // Draw at explicit pixel dimensions. Viewport screenshots can reuse
      // compositor tiles after resizing between successive print jobs.
      const pixels = await page.evaluate(async height => {
        const svg = document.querySelector('svg').cloneNode(true);
        const canvas = document.createElement('canvas');
        canvas.width = 1280;
        canvas.height = height*2;
        svg.setAttribute('width',canvas.width);
        svg.setAttribute('height',canvas.height);
        const image = new Image();
        image.src = 'data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg.outerHTML);
        await image.decode();
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = 'white';
        ctx.fillRect(0,0,canvas.width,canvas.height);
        ctx.drawImage(image,0,0);
        return canvas.toDataURL().split(',')[1];
      }, spec.height);
      fs.writeFileSync(path.join(out,id+'.png'), Buffer.from(pixels, 'base64'));
      await page.pdf({path: path.join(out, id+'.pdf'), preferCSSPageSize:true, printBackground:true});
      console.log(id);
    }
  } finally {
    await browser.close();
  }
}

const args = process.argv.slice(2);
main(args.length ? args : fs.readdirSync(src).filter(f => /^c\d\d-.*\.js$/.test(f)).map(f => f.slice(0,-3)))
  .catch(error => { console.error(error); process.exitCode = 1; });
