/* SPARSE project page. Plain browser JavaScript, no build step and no dependency.
   Every primitive count and image path comes from window.SPARSE_DATA, written by tools/build_assets.py. */
(() => {
  'use strict';
  const el = (id) => document.getElementById(id);
  const asset = (path) => path;
  const D = window.SPARSE_DATA;
  if (!D) return;

  const LABELS = {
    photo: 'Photograph', full: 'Full model', opacity: 'Opacity', lightgaussian: 'LightGaussian', refine: 'REFINE', nanogs: 'NanoGS', sparse: 'SPARSE',
  };
  const THIN = '\u2009';
  const NARROW = '\u202F';
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  //--- small helpers ---------------------------------------------------------
  function make(create, tag, attrs, children) {
    const node = create(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === null || value === undefined || value === false) continue;
      if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of (children || []).flat()) if (child !== null && child !== undefined) node.append(child);
    return node;
  }
  const h = (tag, attrs, ...children) => make((name) => document.createElement(name), tag, attrs, children);
  const count = (value) => Math.round(value).toLocaleString('en-US').replace(/,/g, THIN);
  const percent = (ratio) => `${+(ratio * 100).toFixed(1)}${NARROW}%`;
  let groupId = 0;

  /* A row of radio buttons drawn as one segmented control. render() replaces the options, e.g. when the scene changes. */
  function segmented(target, legend, onChange) {
    const name = `group-${groupId++}`;
    const box = h('div', { class: 'seg' });
    target.append(h('fieldset', {}, h('legend', { text: legend }), box));
    let current = null;
    return {
      get value() { return current; },
      render(options, value) {
        current = options.some((option) => option.value === value && !option.disabled) ? value : (options.find((option) => !option.disabled) || {}).value;
        box.replaceChildren(...options.map((option) => h('label', {},
          h('input', { type: 'radio', name, value: option.value, checked: option.value === current, disabled: option.disabled,
            onchange: () => { current = option.value; onChange(current); } }),
          h('span', { text: option.label }))));
        return current;
      },
    };
  }

  /* Scene thumbnails grouped by dataset. */
  function scenePicker(target, names, value, onChange) {
    const name = `group-${groupId++}`;
    const groups = D.datasets.map((dataset) => ({ name: dataset.name, scenes: dataset.scenes.filter((scene) => names.includes(scene)) })).filter((group) => group.scenes.length);
    target.append(h('fieldset', {}, h('legend', { class: 'visually-hidden', text: 'Scene' }), h('div', { class: 'scenes' }, groups.map((group) =>
      h('div', { class: 'scene-group' }, h('span', { text: group.name }), h('div', { class: 'scene-list' }, group.scenes.map((scene) =>
        h('label', {},
          h('input', { type: 'radio', name, value: scene, checked: scene === value, onchange: () => onChange(scene) }),
          h('img', { src: asset(D.scenes[scene].thumb), alt: '', width: 76, height: 50, loading: 'lazy', decoding: 'async' }),
          h('span', { text: scene })))))))));
  }

  //--- the comparison viewer --------------------------------------------------
  /* Two stacked images with a draggable divider. The divider is a native range input, so it works with a
     pointer, with touch and with the arrow keys. */
  class Viewer {
    constructor(target, { single = false } = {}) {
      this.sides = single ? ['b'] : ['a', 'b'];
      this.images = {};
      this.tags = {};
      for (const side of this.sides) {
        this.images[side] = h('img', { alt: '', decoding: 'sync', draggable: 'false' });
        this.tags[side] = h('div', { class: 'tag' });
      }
      this.range = single ? null : h('input', { type: 'range', min: 0, max: 100, step: 'any', value: 50 });
      this.root = h('div', { class: single ? 'viewer is-single' : 'viewer' },
        h('div', { class: 'pane pane-b' }, this.images.b),
        single ? null : h('div', { class: 'pane pane-a' }, this.images.a),
        single ? null : h('div', { class: 'tags tags-a' }, this.tags.a),
        single ? null : h('div', { class: 'tags tags-b' }, this.tags.b),
        single ? null : h('div', { class: 'divider', 'aria-hidden': 'true' }, h('span', { class: 'grip' })),
        this.range);
      target.append(h('div', { class: 'viewer-frame' }, this.root));
      if (this.range) this.range.addEventListener('input', () => { this.setPosition(+this.range.value); });
      this.request = 0;
      this.visible = false;
      this.wanted = null;
      new IntersectionObserver((entries, observer) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          this.visible = true;
          observer.disconnect();
          if (this.wanted) this.load(this.wanted);
        }
      }, { rootMargin: '700px 0px' }).observe(this.root);
    }

    setPosition(value) {
      this.root.style.setProperty('--pos', `${value}%`);
    }

    setRatio(width, height) {
      (this.root.closest('.instrument') || this.root).style.setProperty('--ratio', (width / height).toFixed(5));
    }

    /* side: { src, label, value }. The images swap together once both have loaded. A single viewer takes only b. */
    set(a, b) {
      this.wanted = { a, b };
      for (const side of this.sides) {
        if (this.range) this.tags[side].replaceChildren(h('b', { text: this.wanted[side].label }), this.wanted[side].value || '');
        this.images[side].alt = this.range ? '' : `${this.wanted[side].label}, ${this.wanted[side].value}`;
      }
      if (this.range) this.range.setAttribute('aria-label', `Divider between ${a.label} on the left and ${b.label} on the right`);
      if (this.visible) this.load(this.wanted);
    }

    load(wanted) {
      const request = ++this.request;
      const pending = this.sides.filter((side) => this.images[side].getAttribute('src') !== wanted[side].src);
      if (!pending.length) { this.root.classList.remove('is-loading'); return; }
      this.root.classList.add('is-loading');
      Promise.all(pending.map((side) => new Promise((resolve) => {
        /* Decode before the swap, so a new state never shows as a blank frame. */
        const probe = new Image();
        probe.src = wanted[side].src;
        probe.decode().then(resolve, resolve);
      }))).then(() => {
        if (request !== this.request) return;
        for (const side of pending) this.images[side].src = wanted[side].src;
        this.root.classList.remove('is-loading');
      });
    }

  }

  const modelSide = (scene, key, label) => {
    const model = D.scenes[scene].models[key];
    return { src: asset(model.img), label: label || LABELS[key], value: model.n ? `${count(model.n)} primitives` : '' };
  };

  /* The line above a viewer: how many primitives the shown model keeps, as a number and as a bar. The count
     reserves the width of its longest value, so the bar keeps its place while the number changes. */
  function readout(target, kept, total) {
    const line = (value) => [h('b', { text: count(value) }), ` of ${count(total)} primitives`];
    target.replaceChildren(
      h('span', { class: 'count' }, h('span', { class: 'sizer', 'aria-hidden': 'true' }, line(total)), h('span', {}, line(kept), ' · ', percent(kept / total))),
      h('span', { class: 'meter', role: 'img', 'aria-label': `${percent(kept / total)} of the primitives kept` }, h('span', { style: `--v:${100 * kept / total}%` })));
  }

  /* A stepped slider with one stop per state. A native range input under the drawn track takes the pointer,
     touch and the arrow keys, and the names under the stops are shortcuts to them. */
  function stepper(target, label, onChange) {
    const input = h('input', { type: 'range', min: 0, step: 1, 'aria-label': label });
    const dots = h('div', { class: 'dots' });
    const names = h('ol', { class: 'names' });
    const root = h('div', { class: 'stepper' }, h('div', { class: 'track' }, h('span', { class: 'fill' }), dots, input), names);
    target.append(root);
    let stops = [];
    function mark(index) {
      root.style.setProperty('--at', stops.length > 1 ? index / (stops.length - 1) : 0);
      [...dots.children].forEach((dot, position) => dot.classList.toggle('is-done', position <= index));
      [...names.children].forEach((item, position) => item.classList.toggle('is-on', position === index));
      input.setAttribute('aria-valuetext', stops[index]);
    }
    input.addEventListener('input', () => { mark(+input.value); onChange(+input.value); });
    return {
      render(labels, index) {
        stops = labels;
        input.max = labels.length - 1;
        input.value = index;
        const place = (position) => `--k:${labels.length > 1 ? position / (labels.length - 1) : 0}`;
        dots.replaceChildren(...labels.map((_, position) => h('span', { style: place(position) })));
        names.replaceChildren(...labels.map((text, position) => h('li', { style: place(position), class: position === 0 ? 'is-first' : position === labels.length - 1 ? 'is-last' : '' },
          h('button', { type: 'button', tabindex: -1, text, onclick: () => { input.value = position; mark(position); onChange(position); } }))));
        mark(index);
      },
    };
  }

  function initTeaser() {
    const { ratios, fps, frames, wide, narrow } = D.teaser;
    const duration = frames / fps / ratios.length;
    const compact = matchMedia('(max-width: 720px)');
    const root = el('teaser');
    const video = root.querySelector('video');
    const play = root.querySelector('.playback');
    let running = !reducedMotion;
    let visible = false;
    let animation;
    function updatePlay() {
      play.classList.toggle('paused', !running);
      play.setAttribute('aria-label', running ? 'Pause teaser' : 'Play teaser');
    }
    function sync() {
      updatePlay();
      if (!visible || !running || document.hidden) { video.pause(); return; }
      video.play().catch((err) => {
        if (err.name !== 'AbortError') { running = false; updatePlay(); }
      });
    }
    const steps = ratios.map((rho, i) => h('button', {
      type: 'button', text: percent(rho), 'aria-label': 'Show ' + percent(rho) + ' retention',
      onclick() {
        video.currentTime = i * duration + 0.5 / fps;
        paint();
      }
    }));
    root.querySelector('.timeline').append(...steps);
    function paint() {
      const now = video.currentTime / duration;
      const active = Math.min(steps.length - 1, Math.floor(now));
      steps.forEach((button, i) => {
        button.setAttribute('aria-pressed', String(active === i));
        button.style.setProperty('--progress', Math.max(0, Math.min(1, now - i)));
      });
    }
    function tick() {
      paint();
      if (!video.paused) animation = requestAnimationFrame(tick);
    }
    function layout() {
      const data = compact.matches ? narrow : wide;
      const time = video.currentTime;
      video.width = data.width;
      video.height = data.height;
      video.poster = asset(data.poster);
      video.src = asset(data.src);
      if (time) video.currentTime = time;
      sync();
    }
    video.addEventListener('playing', () => { cancelAnimationFrame(animation); tick(); });
    video.addEventListener('seeked', paint);
    video.addEventListener('pause', paint);
    play.addEventListener('click', () => { running = !running; sync(); });
    document.addEventListener('visibilitychange', sync);
    compact.addEventListener('change', layout);
    layout();
    paint();
    new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      sync();
    }).observe(video);
  }

  function initFilm() {
    const film = el('film');
    const player = el('player');
    const threshold = 0.5;
    let visible = false;
    let running = !reducedMotion;
    function sync() {
      if (!visible || !running || document.hidden) {
        film.pause();
        return;
      }
      film.play().catch(err => {
        // A browser may require a tap before allowing playback.
        if (err.name !== 'AbortError') running = false;
      });
    }
    film.addEventListener('play', () => player.setAttribute('aria-label', 'Pause method video'));
    film.addEventListener('pause', () => player.setAttribute('aria-label', 'Play method video'));
    player.addEventListener('click', () => {
      running = film.paused;
      if (running && !visible) film.scrollIntoView({block: 'center'});
      sync();
    });
    document.addEventListener('visibilitychange', sync);
    new IntersectionObserver(entries => {
      visible = entries[entries.length - 1].intersectionRatio >= threshold;
      sync();
    }, { threshold, rootMargin: '-54px 0px 0px' }).observe(film);

    const buttons = Array.from(document.querySelectorAll('.chapters button'));
    buttons.forEach((button) => button.addEventListener('click', () => {
      film.currentTime = +button.dataset.start;
      running = true;
      if (!visible || film.getBoundingClientRect().top < 54) film.scrollIntoView({block: 'center'});
      sync();
    }));
    film.addEventListener('timeupdate', () => {
      buttons.forEach((button, i) => {
        const end = +(buttons[i + 1]?.dataset.start || 34);
        const here = film.currentTime >= +button.dataset.start && film.currentTime < end;
        button.setAttribute('aria-current', String(here));
      });
    });
  }

  function initComparisons() {
    const selected = { scene: 'garden', left: 'nanogs', mode: 'baselines', rho: D.rho, index: 0 };
    const split = new Viewer(el('split'));
    const single = new Viewer(el('single'), { single: true });
    const baseOptions = el('baseline-options');
    const ratios = el('budget-options');
    const stages = el('stage-options');
    const left = segmented(baseOptions, 'Left image', (key) => { selected.left = key; update(); });
    const budget = segmented(ratios, 'Retention', (rho) => { selected.rho = rho; update(); });
    const stage = stepper(stages, 'Reduction stage', (index) => { selected.index = index; update(); });
    const descriptions = {
      baselines: 'SPARSE (right) and each reduced baseline retain 10% of the original Gaussians.',
      budgets: 'Full model (left) and SPARSE (right) at the selected retention ratio.',
      stages: 'Intermediate states of a single SPARSE reduction to 10% retention.'
    };
    function update() {
      const { scene, left, mode, rho, index } = selected;
      const current = D.scenes[scene];
      const isStage = mode === 'stages';
      baseOptions.hidden = mode !== 'baselines';
      ratios.hidden = mode !== 'budgets';
      stages.hidden = !isStage;
      el('split').hidden = isStage;
      el('single').hidden = !isStage;
      el('mode-description').textContent = descriptions[mode];
      split.setRatio(current.w, current.h);
      const entry = isStage ? current.states[index] : current.budgets.find(b => b.rho === (mode === 'budgets' ? rho : D.rho));
      if (isStage) {
        single.set(null, { src: asset(entry.img), label: entry.label, value: count(entry.n) + ' primitives' });
      } else if (mode === 'budgets') {
        split.set(modelSide(scene, 'full'), { src: asset(entry.img), label: 'SPARSE · ' + percent(rho), value: count(entry.n) + ' primitives' });
      } else {
        split.set(modelSide(scene, left), modelSide(scene, 'sparse'));
      }
      readout(el('counts'), entry.n, current.n);
    }
    function chooseScene(name) {
      selected.scene = name;
      const scene = D.scenes[name];
      const methods = ['photo', 'full', 'opacity', 'lightgaussian', 'refine', 'nanogs'];
      selected.left = left.render(methods.filter(key => scene.models[key]).map(value => ({ value, label: LABELS[value] })), selected.left);
      selected.rho = budget.render(D.budget_options.map(value => ({
        value, label: percent(value), disabled: !scene.budgets.some(b => b.rho === value)
      })), selected.rho);
      selected.index = Math.min(scene.states.length - 1, selected.index);
      stage.render(scene.states.map(s => s.label.replace('Merge pass ', 'Merge ')), selected.index);
      update();
    }
    const modes = document.querySelectorAll('.modes button');
    modes.forEach(button => button.addEventListener('click', () => {
      modes.forEach(other => other.setAttribute('aria-pressed', String(button === other)));
      selected.mode = button.dataset.mode;
      update();
    }));
    scenePicker(el('scene-picker'), Object.keys(D.scenes), selected.scene, chooseScene);
    chooseScene(selected.scene);
  }

  function initTargets() {
    const viewer = new Viewer(el('target'));
    let index = 0, where = 'inside';
    function update() {
      const entry = D.sectors[index];
      const scene = D.scenes[entry.scene];
      const view = entry.views[where];
      const map = el('layout');
      map.src = asset(entry.layout);
      map.alt = 'Camera layout for ' + entry.scene + '. Blue indicates target cameras. The green star is inside and the red star outside.';
      viewer.setRatio(scene.w, scene.h);
      viewer.set({ src: asset(view.img.all), label: 'All cameras' }, { src: asset(view.img.sector), label: 'Sector cameras' });
    }
    const scenes = segmented(el('sector-scenes'), 'Scene', (i) => { index = i; update(); });
    const position = segmented(el('positions'), 'Test view', (value) => { where = value; update(); });
    scenes.render(D.sectors.map(({scene}, value) => ({ value, label: scene })), index);
    position.render([{ value: 'inside', label: 'Inside' }, { value: 'outside', label: 'Outside' }], where);
    update();
  }

  function initPublication() {
    const bib = el('bibtex');
    const download = el('download');
    download.href = 'data:application/x-bibtex;charset=utf-8,' + encodeURIComponent(bib.textContent + '\n');
    download.hidden = false;
  }

  function initText() {
    const toggle = el('abstract-toggle');
    toggle.onclick = () => {
      const open = el('abstract').hidden;
      el('abstract').hidden = !open;
      el('lead').hidden = open;
      toggle.setAttribute('aria-expanded', String(open));
    };
    const tables = Array.from(el('all-scores').querySelectorAll('table'));
    const choices = tables.map((table, i) => h('button', {
      type: 'button', text: table.dataset.dataset, 'aria-pressed': String(i === 0),
      onclick() {
        tables.forEach((t, j) => {
          t.hidden = i !== j;
          choices[j].setAttribute('aria-pressed', String(i === j));
        });
        el('ghap').hidden = i !== 0;
      }
    }));
    el('datasets').append(...choices);
    el('copy').onclick = async () => {
      try {
        await navigator.clipboard.writeText(el('bibtex').textContent);
        el('copy').textContent = 'Copied';
      } catch {
        const range = document.createRange();
        range.selectNodeContents(el('bibtex'));
        const selection = getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        el('copy').textContent = 'Selected for copying';
      }
      setTimeout(() => { el('copy').textContent = 'Copy BibTeX'; }, 2200);
    };
    const links = Array.from(document.querySelectorAll('.mast nav a'));
    const sections = links.map(a => document.querySelector(a.hash));
    function highlight() {
      const active = sections.findLastIndex(section => section.getBoundingClientRect().top <= 110);
      links.forEach((link, i) => {
        if (active === i) link.setAttribute('aria-current', 'location');
        else link.removeAttribute('aria-current');
      });
    }
    window.addEventListener('scroll', highlight, { passive: true });
    highlight();
  }

  initPublication();
  initText();
  initTeaser();
  initFilm();
  initComparisons();
  initTargets();
})();
