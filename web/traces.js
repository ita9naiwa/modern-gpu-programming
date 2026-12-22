// Small CPU models adjacent to the worked examples. The text, questions
// and solutions also make sense in print and without JavaScript.
(() => {
  const range = n => Array.from({length: n}, (_, i) => i);
  const choice = (name, label, values, initial) => `
    <fieldset><legend>${label}</legend><div>
      ${values.map(([v, text]) => `<label><input type="radio" name="${name}" value="${v}"
        ${v === initial ? 'checked' : ''}><span>${text}</span></label>`).join('')}
    </div></fieldset>`;
  const toggle = (name, text) =>
    `<label class="trace-toggle"><input type="checkbox" name="${name}">${text}</label>`;
  const metrics = pairs => `<div class="trace-metrics">${pairs.map(([name, value]) =>
    `<div>${name}<strong>${value}</strong></div>`).join('')}</div>`;

  // The cells and controls below are all bounded numbers and local labels.
  const kernelQuestions = {
    'rmsnorm-reduce': 'kr-warp-test', 'gemm-start': 'km-dot-test',
    'gemm-swizzle': 'km-bank-test', 'lane-grid': 'km-lane-test', 'fa4-start': 'kf-mask-test',
    'fa4-tmem': 'kf-tmem-test'
  };
  function mount(target, title, description, controls, draw) {
    const spot = document.getElementById(kernelQuestions[target]) || document.getElementById('try-' + target);
    if (!spot) return;
    const model = document.createElement('div');
    model.className = 'trace-model';
    model.innerHTML = `<div class="trace-top"><strong>${title}</strong>
      <button type="button">Reset</button></div><p>${description}</p>
      <div class="trace-controls">${controls}</div>
      <div class="trace-body"></div><div class="trace-feedback" role="status" aria-atomic="true"></div>`;
    const inputs = [...model.querySelectorAll('input')];
    function paint() {
      const data = {};
      for (const el of inputs) {
        if (el.type === 'checkbox') data[el.name] = el.checked;
        else if (el.type === 'range' || el.checked) data[el.name] = Number(el.value);
      }
      const {graph, values, note} = draw(data);
      model.querySelector('.trace-body').innerHTML = graph;
      model.querySelector('.trace-feedback').innerHTML = metrics(values) + `<p>${note}</p>`;
    }
    model.addEventListener('input', paint);
    model.querySelector('button').addEventListener('click', () => {
      for (const el of inputs) {
        if (el.type === 'range') el.value = el.defaultValue;
        else el.checked = el.defaultChecked;
      }
      paint();
    });
    spot.prepend(model);
    paint();
  }

  mount('rmsnorm-reduce', 'Two squares, eight warps',
    'The 3 stays at column 0. Move the 4 across a warp boundary, then let thread 0 use just its own warp’s sum.',
    choice('column', 'Column of the 4', [[31, '31'], [32, '32']], 31)
    + toggle('broken', 'Skip the block reduction'),
    ({column, broken}) => {
      const slots = range(8).map(w => (w === 0 ? 9 : 0) + (w === Math.floor(column / 32) ? 16 : 0));
      const total = broken ? slots[0] : slots.reduce((s, x) => s + x, 0);
      const result = 3 / Math.sqrt(total / 33 + 1e-6);
      return {
        graph: `<div class="trace-strip">${slots.map((x, w) =>
          `<div class="${broken && w ? 'excluded' : x ? 'active' : ''}">
          Warp ${w}<b>${x}</b></div>`).join('')}</div>`,
        values: [['Thread holding 4', column], ['Sum used', total], ['Divisor', 33], ['First output · FP32', result.toFixed(5)]],
        note: total === 9 ? 'Warp 1 has the missing 16. The smaller denominator makes the output too large.'
          : broken ? 'A false pass. Both squares are in warp 0. Move the 4 one column to the right.'
          : 'All eight subtotals take part. Moving the 4 changes its owner but preserves the sum of 25.'
      };
    });

  mount('lane-grid', 'From one 8 × 2 tile to all 128 cells',
    'Select a lane. Read its local row on the left, then find both copies of its column pair. The labels are lane numbers.',
    '<label class="trace-slider">Lane <input type="range" name="lane" min="0" max="31" value="13"></label>'
    + toggle('single', 'Show just the upper-left 8 × 2 tile'),
    ({lane, single}) => {
      const row = Math.floor(lane / 4), pair = lane % 4, col = pair * 2;
      const graph = range(16).map(r => `<span class="axis">${r}</span>` + range(8).map(c => {
        const owner = 4 * (r % 8) + Math.floor(c / 2);
        const cls = [r === 8 ? 'half' : '', c % 2 ? 'end' : ''].join(' ');
        if (single && (r >= 8 || c >= 2)) return `<span class="blank ${cls}"></span>`;
        const mark = single ? r === row : owner === lane;
        return `<span class="${cls} ${mark ? 'active' : ''}">${owner}</span>`;
      }).join('')).join('');
      return {
        graph: `<div class="trace-map owners"><span></span>${range(8).map(i =>
          `<span class="axis">${i}</span>`).join('')}${graph}</div>`,
        values: [['Local row', row], ['Base label', row * 4], ['Shift to the right', '+' + pair], ['Selected lane', lane]],
        note: single ? `Both cells in row ${row} start at ${4*row}. Move ${pair} tile columns to the right to reach lane ${lane}.`
          : `Lane ${lane} holds columns ${col} and ${col+1} of rows ${row} and ${row+8}. The four cells use registers 0–3.`
      };
    });

  mount('gemm-start', 'One output across the K loop',
    'Follow C[17,2] over 512 products. Move the second pair together or leave the 2 behind. The first pair stays at k = 3.',
    choice('depth', 'Tile depth', [[32, '32'], [64, '64'], [128, '128']], 64)
    + choice('pos', 'Position of the 7', [[63, '63'], [64, '64'], [67, '67']], 67)
    + toggle('fixed', 'Keep the 2 at 67'),
    ({depth, pos, fixed}) => {
      const a = fixed ? 67 : pos;
      const parts = range(512 / depth).map(i =>
        (i === 0 ? 30 : 0) + (a === pos && Math.floor(pos / depth) === i ? 14 : 0));
      let running = 0;
      const cells = parts.map((term, i) => {
        running += term;
        return `<div class="${term ? 'active' : ''}">${i}<b>+${term}</b><strong>${running}</strong></div>`;
      });
      return {
        graph: `<div class="trace-products"><div>Tile<b>Add</b><strong>Sum</strong></div>${cells.join('')}</div>`,
        values: [['A has 2 at k', a], ['B has 7 at k', pos], ['Nonzero tiles', parts.filter(Boolean).length], ['C[17,2]', running]],
        note: a !== pos ? 'The 2 and 7 meet zeros. Changing tile depth cannot restore their product.'
          : pos < depth ? 'Both products land in the first tile. This input cannot test whether the second nonzero update adds to the first.'
          : `Tile ${Math.floor(pos/depth)} contributes 14 at local index ${pos%depth}. Each zero tile must preserve the running sum.`
      };
    });

  mount('gemm-swizzle', 'Where does each 16-byte chunk go?',
    'Each cell is a physical slot in a 128-byte BF16 row. The numbers are logical chunk IDs. Follow the highlighted chunks along a write or across eight rows of a read.',
    choice('read', 'One phase', [[0, 'Write row 17'], [1, 'Read chunk 0']], 1)
    + toggle('xor', 'Apply XOR to both transfers'),
    ({read, xor}) => {
      const counts = range(8).map(() => 0);
      const grid = range(8).map(r => `<span class="axis">${16 + r}</span>` + range(8).map(slot => {
        const chunk = xor ? slot ^ r : slot;
        const hit = read ? chunk === 0 : r === 1;
        if (hit) counts[slot]++;
        return `<span class="${hit ? 'active' : ''}">${chunk}</span>`;
      }).join('')).join('');
      return {
        graph: `<div class="trace-map banks"><span class="axis">Slot</span>${range(8).map(i =>
          `<span class="axis">${i}</span>`).join('')}${grid}<span class="axis">Hits</span>${counts.map(n =>
          `<span class="${n > 1 ? 'hot' : 'axis'}">${n}</span>`).join('')}</div>`,
        values: [['Distinct groups', counts.filter(Boolean).length], ['Most hits in one group', Math.max(...counts)],
          ['A[17,3] · element offset', xor ? 1099 : 1091]],
        note: counts[0] === 8 ? 'Eight chunks need banks 0–3. They come from eight different rows, so the bank cannot broadcast one word.'
          : 'One chunk per group. Each group contains four adjacent banks, and the phase covers all 32 banks.'
      };
    });

  mount('fa4-start', 'Who gets a vote in query 129?',
    'Watch the probability bars. Raise a visible score, then let the future key into the calculation. The plotted keys carry essentially all the weight.',
    choice('score', 'Score at key 1', [[5, '5'], [9, '9']], 5)
    + toggle('future', 'Allow key 130'),
    ({score, future}) => {
      const keys = [128, 129, 130, 0, 1], values = [2, -1, 9, 4, 0.5];
      const raw = [1, 3, 32, 2, score];
      const valid = raw.map((x, i) => !future && keys[i] === 130 ? -Infinity : x);
      const peak = Math.max(...valid);
      const weights = valid.map(x => Math.exp(x - peak));
      const denominator = weights.reduce((a, b) => a + b) + 126 * Math.exp(-64 - peak);
      const p = weights.map(w => w / denominator);
      const out = p.reduce((a, w, i) => a + w * values[i], 0);
      const bars = keys.map((k, i) => `<div class="trace-prob"><b>${k}</b><span>${raw[i]}</span>
        <div><div style="width:${p[i]*100}%"></div></div>
        <span>${p[i] ? (p[i]*100).toFixed(2)+'%' : 'Masked'}</span><span>${values[i]}</span></div>`);
      return {
        graph: `<div class="trace-prob axis"><span>Key</span><span>Score</span><span>Probability</span>
          <span>Share</span><span>Value</span></div>${bars.join('')}`,
        values: [['Largest eligible score', peak], ['Weight at key 130', p[2].toFixed(6)], ['Output', out.toFixed(6)]],
        note: future ? 'The future value 9 now dominates. A large score is harmless only when the mask excludes it.'
          : `Key 130 contributes exactly zero. Key 1 carries ${(100*p[4]).toFixed(2)}% of the weight toward its value of 0.5.`
      };
    });

  mount('fa4-tmem', 'What survives the second tile?',
    'Follow TMEM lane 1 of block 1. The blue region changes at the selected step. Each box shows the first few entries of a row.',
    choice('moment', 'Keys 128–255, then keys 0–127', [
      [1, '1 · QKᵀ'], [2, '2 · Pack'], [3, '3 · PV'],
      [4, '4 · QKᵀ'], [5, '5 · Pack'], [6, '6 · PV']
    ], 4) + choice('rise', 'Score at key 1', [[5, '5'], [9, '9']], 5),
    ({moment, rise}) => {
      const left = moment >= 4;
      const next = moment >= 5;
      const correct = next && rise === 9;
      const m = correct ? 9 : 3;
      const alpha = Math.exp(3 - m);
      // Exact FP16 inputs for the three pairs, from the NumPy example below.
      const first = [0.1353759765625, 1];
      const second = rise === 5 ? [0.367919921875, 7.390625] : [0.000911712646484375, 1];
      const pair = next ? second : first;
      const u = (first[0] * 2 - first[1]) * alpha +
        (moment === 6 ? second[0] * 4 + second[1] * 0.5 : 0);
      const ell = (1 + Math.exp(-2)) * alpha +
        (next ? Math.exp(2 - m) + Math.exp(rise - m) + 126 * Math.exp(-64 - m) : 0);
      const region = (label, columns, value, changed) =>
        `<div class="${changed ? 'changed' : ''}"><small>${columns}</small><b>${label}</b>
        <span>${value}</span></div>`;
      const graph = '<div class="tmem-map">' +
        region('S · FP32', '0–127', left ? `16, ${rise * 8}, −512, …` : '8, 24, 256, …', moment === 1 || moment === 4) +
        region('P · FP16', '128–191', moment === 1 ? 'Empty' : pair.map(v => +v.toFixed(6)).join(', '), moment === 2 || moment === 5) +
        region('U · FP32', '192–255', moment < 3 ? 'Empty' : u.toFixed(6), moment === 3 || moment === 6 || (moment === 5 && correct)) + '</div>';
      const notes = [
        'Four MMAs produce S. The 256 belongs to the future key. It is still visible in TMEM.',
        'Thread 1 masks key 130 before computing the maximum. Two packed weights share column 128. The next pair is zero.',
        'Eight MMAs start U. Key 128 contributes twice its rounded weight, and key 129 contributes −1.',
        'The new scores replace S. U still holds the first product. The old P is dead and can be overwritten.',
        correct ? 'The reference jumps to 9. Multiply the old U and the denominator by exp(−6), then form the new weights.'
          : 'Keeping the reference at 3 leaves U untouched for this row. The second weight rounds to 7.390625.',
        'The second PV adds to U. Divide by the unrounded weight sum to get the output. Try the other score and revisit step 5.'
      ];
      return {graph, values: [['Reference m', moment === 1 ? '—' : m],
        ['Weight sum ℓ', moment === 1 ? '0' : ell.toFixed(6)],
        ['Output O[129,0]', moment === 6 ? (u/ell).toFixed(6) : 'Pending']], note: notes[moment - 1]};
    });
})();
