// Geometry shared by the web reader and the print renderer. Coordinates are
// in a 640-unit viewBox. Text positions use the center of the cap-height box.
(function () {
  const C = Object.freeze({
    ink: '#15263b', muted: '#465b73', rule: '#cbd6e2', faint: '#f1f5f9', paper: '#ffffff',
    blue: '#174f99', sky: '#e3efff', teal: '#05665c', mint: '#d8f4eb', orange: '#98420d',
    sand: '#fff0d8', red: '#a3293c', rose: '#ffe4e9', purple: '#6443a0', lilac: '#eee8ff'
  });
  function escape(value) {
    return String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;');
  }
  function rect(x,y,width,height,fill=C.paper,stroke='none',radius=4,strokeWidth=1) {
    return `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="${radius}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}"/>`;
  }
  function line(x1,y1,x2,y2,color=C.rule,width=1,dash='') {
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${color}" stroke-width="${width}"${dash ? ' stroke-dasharray="' + dash + '"' : ''}/>`;
  }
  function path(d,stroke=C.ink,width=2,fill='none') {
    return `<path d="${d}" stroke="${stroke}" stroke-width="${width}" fill="${fill}" stroke-linejoin="round"/>`;
  }
  function arrow(x1,y1,x2,y2,color=C.ink,width=2) {
    const dx = x2-x1, dy = y2-y1, len = Math.hypot(dx,dy);
    if (!len) return '';
    const scale = Math.min(8 + width, len * 0.55) / len;
    const x = dx*scale, y = dy*scale;
    return line(x1,y1,x2-x*0.8,y2-y*0.8,color,width)
      + path(`M${x2} ${y2}l${-x-y*0.48} ${-y+x*0.48}l${y*0.96} ${-x*0.96}Z`, 'none', 0, color);
  }
  function dot(x,y,r,fill=C.blue,stroke='none',strokeWidth=1) {
    return `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeWidth}"/>`;
  }
  function text(x,y,value,size=18,color=C.ink,anchor='middle',weight=500,mono=false) {
    const family = mono ? 'Menlo,DejaVu Sans Mono,monospace' : 'Arial,Helvetica,sans-serif';
    return `<text x="${x}" y="${y+size*0.34}" font-size="${size}" font-family="${family}" font-weight="${weight}" fill="${color}" text-anchor="${anchor}">${escape(value)}</text>`;
  }
  function block(x,y,w,h,label,fill=C.faint,ink=C.ink,size=18) {
    return rect(x,y,w,h,fill) + text(x+w/2,y+h/2,label,size,ink,'middle',600);
  }
  // Row-major drawing order only. Each figure supplies its own logical indices.
  function grid(x,y,cols,rows,w,h,cell) {
    let svg = '';
    for (let r=0; r<rows; r++) {
      for (let c=0; c<cols; c++) svg += cell(r,c,x+c*w,y+r*h);
    }
    return svg;
  }
  const draw = Object.freeze({rect,line,path,arrow,dot,text,block,grid,C});
  const figures = new Map();
  function add(spec) {
    if (figures.has(spec.id)) throw new Error('Duplicate visual: ' + spec.id);
    figures.set(spec.id, spec);
  }
  function initial(spec) {
    return spec.controls.map(control => control.initial);
  }
  function render(spec, values, step = 0) {
    const {svg, note} = spec.render(values, draw, step);
    const markup = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 ${spec.height}" role="img"><title>${escape(spec.title)}</title>${svg}</svg>`;
    return {markup, note};
  }
  globalThis.GPUFigures = {add, figures, render, initial};
})();
