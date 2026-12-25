'use strict';

// Use the same endpoints in the photograph and in the two length views.
function plot(scene, groups, miniature = false) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 ' + scene.width + ' ' + scene.height);
  svg.setAttribute('aria-hidden', 'true');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-width', scene.width * (miniature ? .006 : .0044));
  for (const group of groups) {
    const g = document.createElementNS(svg.namespaceURI, 'g');
    g.setAttribute('class', group + '-set');
    const lines = document.createElementNS(svg.namespaceURI, 'path');
    lines.setAttribute('d', scene[group].map(([x,y,u,v]) => 'M'+x+' '+y+'L'+u+' '+v).join(''));
    if (!miniature) {
      const outline = lines.cloneNode();
      outline.setAttribute('class', 'outline');
      g.append(outline);
    }
    lines.setAttribute('class', group);
    g.append(lines);
    svg.append(g);
  }
  return svg;
}

function addAnnotations(figure) {
  const photo = figure.querySelector('.photo');
  const item = annotations[photo.querySelector('img').getAttribute('src').split('/').pop()];
  const name = figure.querySelector('figcaption').textContent;
  const groups = document.createElement('div');
  groups.className = 'groups';
  photo.append(plot(item, ['shorter', 'long']));
  for (const [key,label] of [['shorter','≤ 160 px'],['long','> 160 px']]) {
    const control = document.createElement('button');
    control.type = 'button';
    control.setAttribute('aria-label', name + ', isolate ' + item[key].length + ' lines ' + label);
    control.setAttribute('aria-pressed', 'false');
    const text = document.createElement('span');
    text.textContent = label;
    control.append(text, plot(item, [key], true));
    control.addEventListener('click', () => {
      const reset = figure.dataset.group === key;
      figure.dataset.group = reset ? 'all' : key;
      for (const b of groups.children) b.setAttribute('aria-pressed', String(!reset && b === control));
    });
    groups.append(control);
  }
  figure.append(groups);
  figure.closest('.showcase').querySelector('.hint').hidden = false;
}

// Rotate real slides instead of cloning buttons and their selection state.
function carousel(root) {
  const track = root.querySelector('.track');
  const slides = Array.from(track.children);
  const dots = document.createElement('div');
  const status = document.createElement('span');
  status.className = 'sr-only';
  status.setAttribute('role', 'status');
  dots.className = 'dots';
  let start = 0;
  let touch;
  function control(parent, css, label, action) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = css;
    b.setAttribute('aria-label', label);
    b.addEventListener('click', action);
    parent.append(b);
  }
  function refresh() {
    const visible = Number(getComputedStyle(root).getPropertyValue('--visible'));
    root.classList.toggle('all-visible', visible >= slides.length);
    root.tabIndex = visible >= slides.length ? -1 : 0;
    Array.from(track.children).forEach((el,i) => { el.inert = i >= visible; });
    Array.from(dots.children).forEach((b,i) => b.setAttribute('aria-current', String(start === i)));
  }
  function show(i) {
    if (root.classList.contains('all-visible')) return;
    const n = slides.length;
    const next = (i + n) % n;
    if (next === start) return;
    const direction = (next - start + n) % n <= n / 2 ? 1 : -1;
    const active = document.activeElement;
    if (track.contains(active)) root.focus({preventScroll:true});
    start = next;
    for (let k=0; k<n; k++) track.append(slides[(start+k)%n]);
    track.scrollLeft = 0;
    refresh();
    status.textContent = 'Showing ' + slides[start].querySelector('figcaption').textContent + ' first.';
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      for (const slide of slides) {
        slide.animate([{ transform: 'translateX(' + direction*15 + '%)', opacity: .6 },
                       { transform: 'none', opacity: 1 }], { duration: 300, easing: 'ease-out' });
      }
    }
  }
  root.tabIndex = 0;
  root.classList.add('enhanced');
  control(root, 'step prev', 'Previous image', () => show(start - 1));
  control(root, 'step next', 'Next image', () => show(start + 1));
  slides.forEach((s,i) => control(dots, '', 'Show ' + s.querySelector('figcaption').textContent, () => show(i)));
  root.append(dots, status);
  root.addEventListener('keydown', e => {
    if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
      e.preventDefault();
      show(start + (e.key === 'ArrowRight' ? 1 : -1));
    }
  });
  track.addEventListener('touchstart', e => { touch = e.touches.length === 1 ? e.touches[0] : null; }, { passive:true });
  track.addEventListener('touchcancel', () => { touch = null; });
  track.addEventListener('touchend', e => {
    if (!touch) return;
    const dx = e.changedTouches[0].clientX - touch.clientX;
    const dy = e.changedTouches[0].clientY - touch.clientY;
    touch = null;
    if (Math.abs(dx) > 42 && Math.abs(dx) > Math.abs(dy)) show(start + (dx < 0 ? 1 : -1));
  }, { passive:true });
  new ResizeObserver(refresh).observe(root);
  refresh();
}

document.querySelectorAll('.scene').forEach(addAnnotations);
document.querySelectorAll('.carousel').forEach(carousel);
const copyButton = document.querySelector('#copy');
const citation = document.querySelector('#bibtex code');
let copyTimer;
copyButton.hidden = false;
copyButton.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(citation.textContent);
    copyButton.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    copyButton.textContent = 'Selected for copying';
  }
  document.querySelector('#copy-status').textContent = copyButton.textContent;
  clearTimeout(copyTimer);
  copyTimer = setTimeout(() => { copyButton.textContent = 'Copy BibTeX'; }, 3000);
});

// Trace a single attention head at two magnifications using the same image coordinates.
function svgNode(tag, attrs) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

function showAttention(root) {
  const [x1, y1, x2, y2] = attention.reference;
  const controls = root.querySelectorAll('.scales button');
  const summary = root.querySelector('.trace-readout');
  const initial = summary.textContent;
  for (const layer of root.querySelectorAll('.locations')) {
    const line = svgNode('line', {x1:x1*500, y1:y1*375, x2:x2*500, y2:y2*375});
    layer.append(line);
    for (const sample of attention.samples) {
      for (const [x,y] of sample.xy) {
        layer.append(svgNode('circle', {cx:x*500, cy:y*375, r:3.8, 'data-map':sample.hw[0]}));
      }
    }
  }
  for (const button of controls) {
    const size = button.dataset.scale;
    const sample = attention.samples.find(s => String(s.hw[0]) === size);
    const weight = sample.attention.reduce((a,b) => a+b, 0);
    const total = (100*weight).toFixed(2) + '%';
    button.querySelector('.bar').style.setProperty('--weight',total);
    button.querySelector('strong').textContent = total;
    button.addEventListener('click', () => {
      const reset = button.getAttribute('aria-pressed') === 'true';
      for (const other of controls) other.setAttribute('aria-pressed', String(!reset && other === button));
      for (const dot of root.querySelectorAll('[data-map]')) {
        dot.classList.toggle('muted', !reset && dot.dataset.map !== size);
      }
      const points = sample.xy.length === 1 ? 'one location' : sample.xy.length + ' locations';
      summary.textContent = reset ? initial :
        size + ' × ' + size + ' contributes ' + total + ' through ' + points + '. Select again to show all scales.';
    });
  }
}

// Reuse each unmarked photograph for both overlays. The coordinates are fractions
// of the original width and height, independent of the network's square input.
function showComparisons(root) {
  const samples = {
    noise: {width:1122, height:1122, label:'A white ottoman in front of a sofa with added Gaussian noise.', note:'Both detectors trace the base of the ottoman. LINEA-L also traces the lower edge of the rug.'},
    motion: {width:1143, height:759, label:'A kitchen and dining area with motion blur.', note:'MambaWeave-L detects two parallel edges below the wall panel on the left.'},
    jpeg: {width:1143, height:766, label:'A living room with stairs and visible JPEG artifacts.', note:'Compare the vertical edges around the doorway behind the chair.'}
  };
  const grid = root.querySelector('.compare-grid');
  const controls = root.querySelectorAll('[data-input]');
  const status = root.querySelector('.observation');
  const modes = grid.querySelectorAll('button[data-mode]');
  function select(key) {
    const scene = samples[key];
    const values = detections[key];
    for (const b of controls) b.setAttribute('aria-pressed', String(b.dataset.input === key));
    for (const panel of grid.querySelectorAll('[data-panel]')) {
      const name = panel.dataset.panel;
      const img = panel.querySelector('img');
      img.width = scene.width;
      img.height = scene.height;
      img.src = 'assets/wireframe-' + key + '.png';
      img.alt = scene.label + (name === 'input' ? '' : ' ' + values[name].length + ' detected line segments.');
      if (name === 'input') continue;
      const overlay = svgNode('svg', {viewBox:'0 0 1000 1000', preserveAspectRatio:'none', 'aria-hidden':'true'});
      const segments = values[name].map(([a,b,c,d]) => 'M'+a*1000+' '+b*1000+'L'+c*1000+' '+d*1000).join('');
      overlay.append(svgNode('path', {d:segments, class:'underlay'}),svgNode('path', {d:segments}));
      panel.querySelector('svg')?.remove();
      panel.querySelector('.comparison-photo').append(overlay);
    }
    status.textContent = scene.note;
  }
  for (const button of controls) button.addEventListener('click', () => select(button.dataset.input));
  for (const button of modes) {
    button.addEventListener('click', () => {
      grid.dataset.mode = button.dataset.mode;
      for (const b of modes) b.setAttribute('aria-pressed', String(b === button));
    });
  }
  select('noise');
}

showAttention(document.querySelector('#attention'));
document.querySelector('.trace').hidden = false;
const comparisonDetails = document.querySelector('.live-comparison');
comparisonDetails.hidden = false;
comparisonDetails.addEventListener('toggle', () => showComparisons(comparisonDetails), { once: true });
