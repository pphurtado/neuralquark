/* Portada: colisión simulada vista en el plano transversal al haz. */
(() => {
  'use strict';
  const canvas = document.getElementById('event');
  const ctx = canvas.getContext('2d');
  const calm = matchMedia('(prefers-reduced-motion: reduce)');
  const LAYERS = [0.16, 0.24, 0.34, 0.46];
  const CALO = 0.6;
  const OUTER = 0.94;
  const CELLS = 72;
  let event, frame = 0;

  /** Cada traza tiene ángulo inicial, curvatura (inversa al momento) y alcance. */
  function generate(seed) {
    const r = NQ.rng(seed);
    const axis = -0.6 + r() * 1.1;
    const tracks = [];
    const add = (phi, pt, kind) =>
      tracks.push({ phi, pt, kind, bend: (r() < 0.5 ? -1 : 1) * 1.5 / pt, end: kind === 'muon' ? 1.25 : CALO });
    [axis, axis + Math.PI + r.normal(0, 0.12)].forEach((a) => {
      const n = 9 + Math.floor(r() * 6);
      for (let i = 0; i < n; i++) add(a + r.normal(0, 0.13), 4 + 22 * r() * r(), 'jet');
    });
    for (let i = 0; i < 26; i++) add(r() * 2 * Math.PI, 0.9 + r() * 1.8, 'soft');
    add(axis + Math.PI / 2 + r.normal(0, 0.25), 14, 'muon');

    const cells = new Float64Array(CELLS);
    tracks.forEach((t) => {
      if (t.kind === 'muon') return;
      const p = point(t, CALO);
      const a = (Math.atan2(p[1], p[0]) + 2 * Math.PI) % (2 * Math.PI);
      cells[Math.floor((a / (2 * Math.PI)) * CELLS) % CELLS] += t.pt;
    });
    return { tracks, cells, axis };
  }

  function point(t, s) {
    const a = t.phi + t.bend * s;
    return [s * Math.cos(a), s * Math.sin(a)];
  }

  function draw(progress) {
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const narrow = w <= 700;
    const R = narrow ? Math.min(w * 0.56, 250) : Math.min(h * 0.62, w * 0.4);
    const cx = narrow ? w * 0.56 : w * 0.76;
    const cy = narrow ? h - R * 0.78 : h * 0.54;
    ctx.translate(cx, cy);

    const ring = (r0, r1, color) => {
      ctx.beginPath();
      ctx.arc(0, 0, r1 * R, 0, 7);
      ctx.arc(0, 0, r0 * R, 0, 7, true);
      ctx.fillStyle = color;
      ctx.fill();
    };
    ring(0, 1.08, '#2443c8');
    ring(0.8, OUTER, '#1c36ab');
    ring(0, CALO, '#1a319c');
    ctx.lineWidth = 1;
    ctx.strokeStyle = '#5b78ee';
    LAYERS.forEach((l) => { ctx.beginPath(); ctx.arc(0, 0, l * R, 0, 7); ctx.stroke(); });
    ctx.strokeStyle = '#2b4fe0';
    ctx.lineWidth = 3;
    for (let i = 0; i < 12; i++) {
      const a = (i / 12) * 2 * Math.PI + 0.13;
      ctx.beginPath();
      ctx.moveTo(0.8 * R * Math.cos(a), 0.8 * R * Math.sin(a));
      ctx.lineTo(OUTER * R * Math.cos(a), OUTER * R * Math.sin(a));
      ctx.stroke();
    }

    const styles = { soft: ['#9db0ff', 1], jet: ['#ffffff', 1.8], muon: ['#ff8a66', 4] };
    event.tracks.forEach((t) => {
      const end = Math.min(t.end, progress * 1.25);
      ctx.beginPath();
      ctx.moveTo(0, 0);
      for (let s = 0.02; s <= end; s += 0.02) {
        const p = point(t, s);
        ctx.lineTo(p[0] * R, p[1] * R);
      }
      [ctx.strokeStyle, ctx.lineWidth] = styles[t.kind];
      ctx.stroke();
      if (t.kind === 'soft') return;
      ctx.fillStyle = ctx.strokeStyle;
      LAYERS.filter((l) => l <= end).forEach((l) => {
        const p = point(t, l);
        ctx.beginPath();
        ctx.arc(p[0] * R, p[1] * R, 2.4, 0, 7);
        ctx.fill();
      });
    });

    const grow = Math.max(0, Math.min(1, (progress * 1.25 - CALO) / 0.2));
    const step = (2 * Math.PI) / CELLS;
    event.cells.forEach((e, i) => {
      if (!e) return;
      const len = Math.min(0.32, 0.013 * e) * grow;
      ctx.beginPath();
      ctx.arc(0, 0, (CALO + 0.012) * R, i * step + 0.008, (i + 1) * step - 0.008);
      ctx.arc(0, 0, (CALO + 0.012 + len) * R, (i + 1) * step - 0.008, i * step + 0.008, true);
      ctx.fillStyle = e > 8 ? '#ff6a40' : '#8ea4ff';
      ctx.fill();
    });

    if (progress < 1) return;
    ctx.font = '600 15px Archivo, Arial, sans-serif';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = '#ffffff';
    ctx.strokeStyle = '#2443c8';
    ctx.lineWidth = 6;
    ctx.lineJoin = 'round';
    const label = (text, x, y) => {
      const half = ctx.measureText(text).width / 2 + 10;
      ctx.textAlign = 'center';
      const place = [text, Math.max(half - cx, Math.min(w - half - cx, x)), Math.max(12 - cy, Math.min(h - 14 - cy, y))];
      ctx.strokeText(...place);
      ctx.fillText(...place);
    };
    const at = (a, r) => [r * R * Math.cos(a), r * R * Math.sin(a)];
    label('Jet', ...at(event.axis + 0.42, 0.7));
    label('Jet', ...at(event.axis + Math.PI + 0.42, 0.7));
    const mu = event.tracks[event.tracks.length - 1];
    const m = point(mu, 0.87);
    label('Muon', m[0] * R + 34, m[1] * R);
  }

  function collide(seed, animate) {
    event = generate(seed);
    cancelAnimationFrame(frame);
    if (!animate || calm.matches) return draw(1);
    const start = performance.now();
    const tick = (now) => {
      const p = Math.min(1, Math.max(0, now - start) / 900);
      draw(p);
      if (p < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
  }

  collide(12, false);
  document.getElementById('collide').addEventListener('click', () => collide(Math.floor(Math.random() * 1e9), true));
  const redraw = () => { cancelAnimationFrame(frame); draw(1); };
  new ResizeObserver(redraw).observe(canvas);
  if (document.fonts) document.fonts.ready.then(redraw);
})();
