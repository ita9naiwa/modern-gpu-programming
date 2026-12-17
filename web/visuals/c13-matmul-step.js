GPUFigures.add({
  id: 'c13-matmul-step',
  title: 'Which input tiles contribute to C[2,257]?',
  printCaption: 'Each strip spans 64 tiles. White lines divide the B strip into groups of eight. At step 1 the orange pair contributes products 64 through 127 to each entry of the output tile.',
  controls: [{label: 'K step', min: 0, max: 63, initial: 1}],
  height: 361,
  render([k], {rect, text, arrow, line, C}) {
    // Keep one row of A tiles and one column of B tiles in view.
    const start = k*64, end = start+63;
    let svg = text(15, 21, 'A tile row 0', 20, C.blue, 'start', 650)
      + text(620, 21, 'Step '+k+'    ·    K indices '+start+'–'+end, 20, C.ink, 'end', 650)
      + text(15, 117, 'B tile column 1', 20, C.teal, 'start', 650);
    for (let j=0; j<64; j++) {
      svg += rect(16+9.5*j, 41, 8.5, 41, j===k ? C.orange : j<k ? C.blue : C.sky, 'none', 0);
    }
    svg += rect(36, 132, 88, 208, C.mint, 'none', 0)
      + rect(36, 132, 88, 3.25*k, C.teal, 'none', 0)
      + rect(36, 132+3.25*k, 88, 3.25, C.orange, 'none', 0);
    for (let j=8; j<64; j+=8) {
      const y = 132+3.25*j;
      svg += line(36, y, 124, y, C.paper, 1);
    }
    svg += arrow(20.25+9.5*k, 101, 20.25+9.5*k, 82, C.orange, 3)
      + arrow(146, 133.625+3.25*k, 125, 133.625+3.25*k, C.orange, 3);
    const x = 393;
    svg += text(x, 138, 'A (0,'+k+')   ×   B ('+k+',1)', 22, C.orange, 'middle', 650)
      + arrow(x, 160, x, 185, C.orange)
      + rect(175, 191, 436, 84, C.faint, C.rule)
      + text(x, 214, 'C tile (0,1)   ·   128 × 256', 20, C.ink, 'middle', 650)
      + text(x, 249, 'C[2,257] lies at local position (2,1)', 19, C.ink)
      + text(x, 314, (end+1)+' of 4,096 products accumulated', 20, C.blue, 'middle', 600);
    return {svg, note: 'Each strip has 64 tiles. White lines group the B tiles by eights. Orange marks the current pair. Dark blue and green mark completed steps. '+(k===63
      ? 'The final pair contributes K indices 4032 through 4095 before the store.'
      : 'Only the K index changes on the next step.')};
  }
});
