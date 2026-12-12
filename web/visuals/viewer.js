// Enhance the unnumbered print figures in place. A plain file:// reader works
// without a module loader, a server or a fetch. No state leaves this page.
(function () {
  const { figures, render, initial } = GPUFigures;
  const element = (tag, cls, label) => {
    const el = document.createElement(tag);
    if (cls) el.className = cls;
    if (label) el.textContent = label;
    return el;
  };
  const button = (cls, label, onClick) => {
    const btn = element('button', cls, label);
    btn.type = 'button';
    btn.addEventListener('click', onClick);
    return btn;
  };

  function mount(figure, spec) {
    let values = initial(spec), step = 0;
    const sync = [];
    const title = element('a', 'visual-title', spec.title);
    title.href = '#' + spec.id;
    const header = element('div', 'visual-head');
    const controls = element('div', 'visual-controls');
    const scene = element('div', 'visual-scene');
    const note = element('figcaption', 'visual-note');
    note.setAttribute('aria-live', 'polite');
    note.setAttribute('aria-atomic', 'true');

    function update() {
      const {markup, note: description} = render(spec, values, step);
      scene.innerHTML = markup;
      note.textContent = description;
      for (const fn of sync) fn();
    }
    const reset = button('visual-tool', 'Reset', () => {
      step = 0;
      values = initial(spec);
      scene.scrollLeft = 0;
      scene.classList.remove('visual-large');
      zoom.textContent = 'Zoom in';
      update();
    });
    const zoom = button('visual-tool', 'Zoom in', () => {
      const enlarged = scene.classList.toggle('visual-large');
      zoom.textContent = enlarged ? 'Fit width' : 'Zoom in';
      if (!enlarged) scene.scrollLeft = 0;
    });
    header.append(title, reset, zoom);
    scene.addEventListener('click', () => zoom.click());

    function choices(group, options, read, select) {
      const buttons = options.map((option, i) => button('', option, () => {
        select(i);
        update();
      }));
      group.append(...buttons);
      sync.push(() => buttons.forEach((btn, i) => {
        btn.setAttribute('aria-pressed', String(i === read()));
      }));
    }

    if (spec.steps) {
      const steps = element('div', 'visual-steps');
      steps.setAttribute('role', 'group');
      steps.setAttribute('aria-label', 'Steps');
      choices(steps, spec.steps.map((label, i) => (i + 1) + '  ' + label), () => step, i => step = i);
      controls.append(steps);
    }
    spec.controls.forEach((control, i) => {
      const group = element('div', 'visual-set');
      const label = element('span', 'visual-label', control.label);
      label.id = spec.id + '-label-' + i;
      group.setAttribute('role', 'group');
      group.setAttribute('aria-labelledby', label.id);
      group.append(label);
      if (control.options) {
        choices(group, control.options, () => values[i], value => values[i] = value);
      } else {
        const slider = element('input');
        slider.type = 'range';
        slider.min = control.min;
        slider.max = control.max;
        slider.step = control.step || 1;
        slider.setAttribute('aria-labelledby', label.id);
        slider.addEventListener('input', () => {
          values[i] = slider.valueAsNumber;
          update();
        });
        const value = element('span', 'visual-value');
        sync.push(() => {
          slider.value = values[i];
          value.textContent = values[i] + (control.suffix || '');
          slider.setAttribute('aria-valuetext', value.textContent);
        });
        group.append(slider, value);
      }
      controls.append(group);
    });

    // A large reference chart stays available alongside its smaller worked example.
    const full = spec.full && document.getElementById(spec.full);
    if (full && full === figure.nextElementSibling) {
      const detail = element('details', 'visual-reference');
      const number = full.querySelector('figcaption strong')?.textContent.trim().replace(/\.$/, '');
      const summary = element('summary', '', 'Full diagram' + (number ? ' · ' + number : ''));
      full.before(detail);
      detail.append(summary, full);
      const reveal = () => {
        if (location.hash === '#' + full.id) detail.open = true;
      };
      reveal();
      window.addEventListener('hashchange', reveal);
      figure.classList.add('has-reference');
    }

    update();
    figure.replaceChildren(header, controls, scene, note);
    figure.setAttribute('aria-label', spec.title);
    figure.classList.add('ready');
  }

  document.querySelectorAll('figure.visual').forEach(figure => {
    const spec = figures.get(figure.id);
    if (spec) mount(figure, spec);
  });
})();
