GPUFigures.add({
  id: 'c06-bank-diagonal',
  title: 'One column of the tile, one or 32 banks',
  printCaption: 'The numbers are shared-memory word offsets. A stride of 32 sends all four reads to bank 0. With a stride of 33, successive reads move one bank to the right.',
  controls: [{label: 'Lane', options: ['0','1','2','3'], initial: 2}],
  height: 336,
  render([lane], {text, rect, line, C}) {
    let svg = line(320, 5, 320, 276, C.rule);
    for (const [x, pitch, color, tint] of [[5,32,C.blue,C.sky],[332,33,C.teal,C.mint]]) {
      svg += text(x+151, 23, pitch + ' words per row', 22, color, 'middle', 700)
        + text(x+8, 59, 'Bank', 18, C.muted, 'start', 650);
      for (const [j,b] of [0,1,2,3,31].entries()) {
        const left = x + 59 + j*45 + (b===31 ? 21 : 0);
        svg += text(left+21, 59, b, 19, color, 'middle', 700);
        for (let r=0; r<4; ++r) {
          const y = 79 + r*43, n = 32*r+b;
          const hit = n === pitch*r, picked = hit && r===lane;
          svg += rect(left, y, 42, 40, picked ? C.orange : hit ? tint : C.faint,
            hit ? (picked ? C.orange : color) : C.rule, 4, hit ? 2 : 1)
            + text(left+21, y+20, n, 18, picked ? C.paper : hit ? color : C.muted, 'middle', hit ? 700 : 450);
          if (b===31) svg += text(left-12,y+16,'…',17,C.muted);
          if (b===0) svg += text(x+53,y+20,'L'+r,18,r===lane ? C.orange : C.ink,'end',650);
        }
      }
      const word = lane*pitch;
      svg += text(x+151, 275, 'Word ' + word + '  →  bank ' + word%32, 20, color, 'middle', 700);
    }
    svg += text(320, 315, 'Lane ' + lane + ' reads tile[' + lane + ', 0] in both layouts.', 21, C.ink, 'middle', 600);
    return {svg, note: 'L0–L3 are the first four lanes. Each horizontal strip holds 32 words. The highlighted word for lane '
      + lane + ' moves from offset ' + 32*lane + ' to offset ' + 33*lane + ' with one padding word per row.'};
  }
});
