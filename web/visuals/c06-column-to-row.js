GPUFigures.add({
  id: 'c06-column-to-row',
  title: 'From a column to a row',
  printCaption: 'On the first pass, lanes 0–3 copy the first four entries of column 0 into row 0. Lane 2 carries the value 17 from tile[2, 0] to gOut[0, 2].',
  controls: [{label: 'Lane', options: ['0','1','2','3'], initial: 2}],
  height: 374,
  render([lane], {text, rect, path, arrow, C}) {
    const values = ['a','b','17','d'];
    let svg = text(15, 22, 'Shared memory', 22, C.blue, 'start', 700)
      + text(15, 51, 'Column 0 of tile', 20, C.ink, 'start')
      + text(602, 22, 'Global memory', 22, C.teal, 'end', 700)
      + text(602, 51, 'Row 0 of gOut', 20, C.ink, 'end');
    for (let i = 0; i < 4; ++i) {
      const on = i === lane, ink = on ? C.orange : C.muted;
      const y = 131 + 49*i, x = 324 + 79*i;
      const weight = on ? 750 : 500;
      // The height of a read becomes the horizontal position of its store.
      svg += text(68, y, 'row ' + i, 18, ink, 'end', weight)
        + rect(78, y - 22, 68, 44, on ? C.sand : C.sky, on ? ink : C.rule, 5, on ? 2.4 : 1)
        + text(112, y, values[i], 24, on ? ink : C.blue, 'middle', 700)
        + text(x, 82, 'col ' + i, 18, ink, 'middle', weight)
        + rect(x - 37, 96, 74, 41, on ? C.sand : C.mint, on ? ink : C.rule, 5, on ? 2.4 : 1)
        + text(x, 116, values[i], 24, on ? ink : C.teal, 'middle', 700);
      const ty = y + 32, w = on ? 3.8 : 1.8;
      svg += path('M148 ' + y + ' H163 Q172 ' + y + ' 172 ' + (y+9)
        + ' V' + (ty-9) + ' Q172 ' + ty + ' 181 ' + ty
        + ' H' + (x-11) + ' Q' + x + ' ' + ty + ' ' + x + ' ' + (ty-11), on ? ink : '#879db0', w)
        + arrow(x, ty-11, x, 140, on ? ink : '#879db0', w)
        + rect(190, ty-16, 80, 32, on ? C.orange : C.paper, on ? C.orange : C.rule, 15)
        + text(230, ty, 'lane ' + i, 18, on ? C.paper : C.muted, 'middle', weight);
    }
    svg += text(237, 352, 'tile[' + lane + ', 0]', 22, C.blue, 'end', 650, true)
      + arrow(258, 352, 349, 352, C.orange, 3)
      + text(367, 352, 'gOut[0, ' + lane + ']', 22, C.teal, 'start', 650, true);
    return {svg, note: 'Lane ' + lane + ' copies ' + values[lane] + ' from row ' + lane
      + ' of the shared tile to column ' + lane + ' of the output. Lanes 4–31 fill the rest of that row.'};
  }
});
