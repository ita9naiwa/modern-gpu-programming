// The table and derivation remain readable in print and without JavaScript.
(() => {
  const table = document.querySelector('#one-head .tablewrap');
  if (!table) return;
  const lab = document.createElement('div');
  lab.className = 'head-demo';
  lab.innerHTML = `
    <fieldset>
      <legend>Can the future change the first output?</legend>
      <div class="head-options">
        <span>Last input of token 1</span>
        <label><input type="radio" name="last" value="5" checked> +5</label>
        <label><input type="radio" name="last" value="-5"> −5</label>
      </div>
      <label><input type="checkbox" name="future"> Let token 0 see token 1</label>
    </fieldset>
    <div class="head-results" role="status" aria-live="polite" aria-atomic="true">
      <div>Output 0<strong></strong><small></small></div>
      <div>Output 1<strong></strong><small></small></div>
    </div>`;
  table.after(lab);
  const results = lab.querySelectorAll('.head-results > div');
  function render() {
    const last = Number(lab.querySelector('input[name="last"]:checked').value);
    const future = lab.querySelector('input[name="future"]').checked;
    // Both rows have squared length 25. The projection has two nonzero rows.
    const s = 1 / Math.sqrt(25 / 5 + 1e-6);
    const keys = [4 * s, last * s];
    const values = [7 * s, last * s];
    [3 * s, 0].forEach((query, i) => {
      const count = i === 0 && !future ? 1 : 2;
      const scores = keys.slice(0, count).map(k => query * k);
      const peak = Math.max(...scores);
      const weights = scores.map(x => Math.exp(x - peak));
      const sum = weights.reduce((a, b) => a + b, 0);
      const output = weights.reduce((a, w, j) => a + w * values[j], 0) / sum;
      results[i].querySelector('strong').textContent = output.toFixed(5);
      results[i].querySelector('small').textContent = count === 1 ? 'Only token 0' :
        weights.map((w, j) => (100 * w / sum).toFixed(1) + '% from token ' + j).join(' + ');
    });
  }
  lab.addEventListener('change', render);
  render();
})();
