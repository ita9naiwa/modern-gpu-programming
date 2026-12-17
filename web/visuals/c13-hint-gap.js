GPUFigures.add({
  id: 'c13-hint-gap',
  title: 'How much of the K2P timing gap remains?',
  printCaption: 'In the B300 occupancy experiment, the gap between cuTile and the paired Triton call falls from 46.923 to 5.307 microseconds. Each pair uses the same 4,096-column row width.',
  controls: [{label: 'Quantity', options: ['Time per call', 'Extra cuTile time'], initial: 0}],
  height: 317,
  render([gap], {text, line, rect, dot, C}) {
    const rows = [[70.981,24.058], [43.709,23.923], [29.472,24.165]];
    const x = us => 130+us*5.85;
    let svg = text(14, 19, 'cuTile hint', 18, C.muted, 'start', 650);
    if (gap) {
      svg += text(363, 19, 'cuTile minus Triton (µs)', 19, C.orange, 'middle', 650);
    } else {
      svg += dot(222, 19, 6, C.blue) + text(237, 19, 'Triton', 19, C.blue, 'start', 600)
        + dot(406, 19, 6, C.teal) + text(421, 19, 'cuTile', 19, C.teal, 'start', 600);
    }
    for (let us=0; us<=80; us+=20) {
      svg += line(x(us), 46, x(us), 265, C.rule, 1, '3 3')
        + text(x(us), 289, us+' µs', 16, C.muted);
    }
    rows.forEach(([cutile,triton],i) => {
      const y = 80+i*75;
      svg += text(14, y, ['Default','2 CTAs','4 CTAs'][i], 19, C.ink, 'start', 650);
      if (gap) {
        svg += rect(x(0), y-13, x(cutile-triton)-x(0), 26, C.orange)
          + text(x(cutile-triton)+11, y, (cutile-triton).toFixed(3), 19, C.orange, 'start', 650);
      } else {
        svg += line(x(triton), y, x(cutile), y, C.muted, 2)
          + dot(x(triton), y, 7, C.blue) + dot(x(cutile), y, 7, C.teal)
          + text(x(triton)-13, y, triton.toFixed(3), 19, C.blue, 'end', 650)
          + text(x(cutile)+13, y, cutile.toFixed(3), 19, C.teal, 'start', 650);
      }
    });
    return {svg, note: gap
      ? 'The four-CTA hint closed about 89% of the original gap. The log does not isolate the effect of register count.'
      : 'The line joins measurements from the same run. Each hint targets a number of resident CTAs per SM. The compiler may choose a different allocation.'};
  }
});
