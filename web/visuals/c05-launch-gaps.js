GPUFigures.add({
  id: 'c05-launch-gaps',
  title: 'When does a faster kernel leave the GPU waiting?',
  printCaption: 'Dispatching a 3.2-microsecond kernel every 5 microseconds leaves a 1.8-microsecond gap. The modeled idle share is 35.9% over 300 kernels.',
  controls: [
    {label: 'Kernel time', options: ['1 µs', '2 µs', '3.2 µs', '4.5 µs', '5 µs', '7.5 µs'], initial: 2},
    {label: 'Dispatch', options: ['Eager', 'CUDA Graph'], initial: 0}
  ],
  height: 273,
  render([duration, graph], {rect, line, text, dot, arrow, C}) {
    const kernel = [1, 2, 3.2, 4.5, 5, 7.5][duration];
    const dispatch = graph ? 1.5 : 5;
    const overhead = graph ? 10 : 0;
    const period = Math.max(dispatch, kernel);
    const gap = period - kernel;
    const total = 299 * period + kernel + overhead;
    const idle = 100 * (1 - 300 * kernel / total);
    const span = 4 * period + kernel;
    const scale = 494 / span;
    const x = t => 114 + t * scale;
    let svg = text(16, 18, 'First five kernels  ·  one stream', 18, C.ink, 'start', 600);
    svg += text(624, 18, gap.toFixed(1) + ' µs gap per interval', 18, gap ? C.orange : C.teal, 'end', 600);
    svg += text(16, 69, 'Dispatch', 17, C.blue, 'start', 600);
    svg += text(16, 148, 'GPU', 17, C.teal, 'start', 600);
    svg += line(114, 69, 608, 69);
    for (let i = 0; i < 5; i++) {
      const issued = x(dispatch * i);
      const start = x(period * i);
      svg += dot(issued, 69, 5, C.blue);
      svg += arrow(issued, 77, start, 124, C.blue, 1.8);
      svg += rect(start, 131, scale * kernel - 1, 35, C.teal, 'none', 2);
      svg += text(start + scale * kernel / 2, 148, i + 1, 16, C.paper, 'middle', 600);
      if (gap > 0 && i < 4) svg += rect(start + scale * kernel, 131, scale * gap, 35, C.sand, 'none', 1);
    }
    svg += line(114, 181, 608, 181, C.muted);
    for (let i = 0; i <= 4; i++) {
      const t = span * i / 4;
      svg += line(x(t), 178, x(t), 186, C.muted);
      svg += text(x(t), 201, +t.toFixed(2), 16, C.muted);
    }
    svg += text(16, 201, 'Time (µs)', 16, C.muted, 'start');
    svg += line(16, 224, 624, 224);
    svg += text(16, 249, '300 kernels  ·  ' + total.toFixed(1) + ' µs', 20, C.ink, 'start', 600);
    svg += text(624, 249, Math.max(0, idle).toFixed(1) + '% idle', 20, C.orange, 'end', 600);
    const note = 'Kernels start every max(' + kernel + ', ' + dispatch + ') = ' + period + ' µs. ' +
      (graph ? 'The step total includes 10 µs of graph startup before the timeline.' :
        'This model starts at the first dispatch and adds no gap after the last kernel.');
    return {svg, note};
  }
});
