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
    Array.from(track.children).forEach((el,i) => { el.inert = i >= visible; });
    Array.from(dots.children).forEach((b,i) => b.setAttribute('aria-current', String(start === i)));
  }
  function show(i) {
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

