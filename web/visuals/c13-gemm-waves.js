GPUFigures.add({
  id: 'c13-gemm-waves',
  title: 'How much of the fourth wave is idle?',
  printCaption: 'With equal block times, 512 blocks on 148 SMs require four waves. The last wave uses 68 SMs and leaves 80 idle, or 13.5 percent of the slots across all four waves.',
  controls: [{label: 'Grid size', min: 444, max: 592, initial: 512, suffix:' blocks'}],
  height: 345,
  render([count], {rect, line, text, C}) {
    const waves = Math.ceil(count/148), idle = waves*148-count;
    let svg = text(20, 23, 'One block per SM', 20, C.ink, 'start', 650)
      + text(620, 23, count+' / 148 = '+(count/148).toFixed(2)+' waves', 20, C.ink, 'end', 650);
    for (let w=0; w<waves; w++) {
      const x = 17+153*w, busy = Math.min(148, count-148*w), free = 148-busy;
      svg += text(x+72, 65, 'Wave '+(w+1), 19, C.muted, 'middle', 600)
        + rect(x, 87, 146, 148, C.sand, C.rule, 0)
        + rect(x, 87+free, 146, busy, C.teal, 'none', 0);
      if (free>0) {
        if (free>=32) svg += text(x+73, 87+free/2, free+' idle', 19, C.orange, 'middle', 650);
        if (busy>=32) svg += text(x+73, 235-busy/2, busy+' busy', 19, C.paper, 'middle', 650);
      } else svg += text(x+73, 161, '148 busy', 19, C.paper, 'middle', 650);
      svg += text(x+73, 260, (w*148+busy)+' done', 18, C.muted, 'middle', 600);
    }
    svg += line(16, 285, 624, 285, C.rule)
      + text(320, 315, idle+' idle slots / '+(148*waves)+' total = '+(100*idle/(148*waves)).toFixed(1)+'% unused', 21, C.ink, 'middle', 650);
    return {svg, note: count===444 ? 'Three waves fill all 148 SMs. One more block adds a fourth wave.'
      : 'The counts below the bars are cumulative. Three waves finish 444 blocks. The remaining '+(count-444)+' '+(count===445?'block uses':'blocks use')+' '+(count-444)+(count===445?' SM':' SMs')+' for the final quarter of the run. This model assumes equal block times.'};
  }
});
