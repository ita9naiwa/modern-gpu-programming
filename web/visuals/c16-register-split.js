GPUFigures.add({
  id: 'c16-register-split',
  title: 'Which register splits fit one 640-thread CTA?',
  printCaption: 'The 128 system threads at 64 registers and 512 consumer threads at 104 registers use 61,440 of the 65,536 registers on one B300 SM.',
  controls: [
    {label: 'Registers per system thread', min: 48, max: 96, step: 8, initial: 64},
    {label: 'Per consumer thread', options: ['104', '112', '120'], initial: 0}
  ],
  height: 330,
  render([system, index], {rect, text, line, C}) {
    const consumers = [104, 112, 120];
    const capacity = 65536;
    const systemRegs = 128 * system;
    const consumerRegs = 512 * consumers[index];
    const spare = capacity - systemRegs - consumerRegs;
    const fmt = n => n.toLocaleString('en-US');
    const scale = 525 / capacity;
    let svg = text(18, 18, '128 × ' + system + ' = ' + fmt(systemRegs) + ' system', 18, C.blue, 'start', 600);
    svg += text(622, 18, '512 × ' + consumers[index] + ' = ' + fmt(consumerRegs) + ' consumer', 18, C.purple, 'end', 600);
    svg += rect(18, 44, 525, 30, C.faint, C.rule, 0);
    svg += rect(18, 44, systemRegs * scale, 30, C.blue, 'none', 0);
    svg += rect(18 + systemRegs * scale, 44, Math.min(capacity - systemRegs, consumerRegs) * scale, 30, C.purple, 'none', 0);
    if (spare < 0) svg += rect(543, 44, -spare * scale, 30, C.red, 'none', 0);
    svg += line(543, 33, 543, 85, C.ink, 2);
    svg += text(543, 100, '65,536 limit', 16, C.ink, 'middle', 600);
    svg += text(18, 100, fmt(Math.abs(spare)) + (spare < 0 ? ' over budget' : ' spare'), 19, spare < 0 ? C.red : C.teal, 'start', 700);

    svg += text(18, 146, 'Consumer', 17, C.muted, 'start', 600);
    svg += text(369, 130, 'System registers per thread', 17, C.muted, 'middle', 600);
    for (let i = 0; i < 7; i++) {
      const sys = 48 + 8 * i;
      const x = 118 + i * 73;
      svg += text(x + 34, 160, sys, 17, sys === system ? C.ink : C.muted, 'middle', sys === system ? 700 : 500);
      consumers.forEach((cons, j) => {
        const y = 178 + 47 * j;
        const active = sys === system && j === index;
        const fits = 128 * sys + 512 * cons <= capacity;
        const color = fits ? C.teal : C.red;
        if (i === 0) svg += text(91, y + 20, cons, 18, j === index ? C.ink : C.muted, 'end', j === index ? 700 : 500);
        svg += rect(x, y, 67, 40, active ? color : fits ? C.mint : C.rose, active ? C.ink : 'none', 3, 2);
        svg += text(x + 33.5, y + 20, fits ? 'Fits' : 'Over', 16, active ? C.paper : color, 'middle', active ? 700 : 500);
      });
    }
    return {svg, note: 'Adding eight registers to each consumer costs 4,096 registers per CTA. Adding eight to each system thread costs only 1,024.'};
  }
});
