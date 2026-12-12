GPUFigures.add({
  id: 'c16-barrier-word',
  title: 'When does the 32-bit barrier flip its phase?',
  printCaption: 'After CTA 0 and 146 followers arrive, bit 31 still holds the initial phase. The last follower adds one, flipping the phase and clearing the low 31 bits.',
  controls: [
    {label: 'CTA 0 arrives', options: ['First', 'Last'], initial: 0},
    {label: 'Arrivals out of 148', min: 0, max: 148, initial: 147}
  ],
  height: 285,
  render([order, arrivals], {rect, text, line, C}) {
    const tag = 2 ** 31;
    const leader = order === 0 ? arrivals > 0 : arrivals === 148;
    const followers = arrivals - Number(leader);
    const added = (leader ? tag - 147 : 0) + followers;
    const done = arrivals === 148;
    const accent = done ? C.teal : C.orange;
    let svg = text(16, 18, 'CTA 0   ' + (leader ? '+ 0x7FFFFF6D' : 'pending'), 18, C.ink, 'start', 600);
    svg += text(624, 18, 'Followers   ' + followers + ' × (+1)', 18, C.ink, 'end', 600);
    for (const epoch of [0, 1]) {
      const value = (epoch * tag + added) >>> 0;
      const hex = '0x' + value.toString(16).toUpperCase().padStart(8, '0');
      const top = 57 + epoch * 91;
      svg += text(16, top, 'Epoch ' + epoch, 17, C.muted, 'start', 600);
      svg += text(321, top, hex, 20, C.ink, 'middle', 700, true);
      svg += text(624, top, 'Phase ' + epoch + ' → ' + (value >>> 31), 18, accent, 'end', 700);
      for (let i = 0; i < 32; i++) {
        const bit = (value >>> (31 - i)) & 1;
        const x = 16 + i * 18 + 5 * Math.floor(i / 4);
        const ink = i === 0 ? C.paper : bit ? C.blue : C.muted;
        svg += rect(x, top + 21, 17, 34, i === 0 ? accent : bit ? C.sky : C.faint, 'none', 2);
        svg += text(x + 8.5, top + 38, bit, 16, ink, 'middle', 700, true);
      }
    }
    svg += line(16, 226, 624, 226, C.rule);
    svg += rect(16, 243, 16, 22, accent, 'none', 2);
    svg += text(42, 254, 'Bit 31', 17, accent, 'start', 700);
    svg += text(624, 254, done ? 'Phase flipped   ·   low bits reset' : 'Waiting for ' + (148 - arrivals) + ' more', 19, accent, 'end', 700);
    const note = done
      ? 'The contributions sum to 2^31 in either order. Unsigned addition wraps the word to zero at the end of epoch 1.'
      : leader
        ? 'CTA 0 added 2^31 − 147. The final follower carries into bit 31. Move the slider to 148 to see the carry in both epochs.'
        : 'Without CTA 0 the followers can add at most 147. The high bit keeps its starting value until all 148 CTAs arrive.';
    return {svg, note};
  }
});
