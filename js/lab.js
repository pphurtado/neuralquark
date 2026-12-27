/* Laboratorio: entrena la red en directo y dibuja sus resultados. */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const { rng, sample, scale, Network, roc, MASS_MAX } = NQ;
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();
  const RED = color('--red'), BLUE = color('--blue'), INK = color('--ink'), SOFT = color('--soft'), LINE = color('--line');
  const MAX_EPOCHS = 200;
  const EXPECTED = { s: 300, b: 10000 };
  const BINS = 40;

  const r = rng(2024);
  const train = sample(r, 500, 500);
  const evalSet = sample(r, 2000, 6000);
  const labels = evalSet.map((d) => d.y);
  const nS = labels.reduce((a, b) => a + b, 0);
  const nB = labels.length - nS;

  let net, epoch, loss, scores, curve, running = false, autoStarted = false;

  const es = (n, digits) => n.toLocaleString('es-ES', { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const threshold = () => Number($('threshold').value);

  function reset() {
    net = new Network([2, Number($('neurons').value), Number($('neurons').value), 1], 5);
    epoch = 0;
    loss = null;
    evaluate();
    render();
  }

  function evaluate() {
    scores = evalSet.map((d) => net.predict(scale(d.m, d.t)));
    curve = roc(scores, labels);
  }

  /** Prepara un lienzo nítido y devuelve su contexto y sus escalas. */
  function plot(id, xMax, yMax, margin) {
    const c = $(id);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const w = c.clientWidth, h = c.clientHeight;
    c.width = w * dpr;
    c.height = h * dpr;
    const g = c.getContext('2d');
    g.scale(dpr, dpr);
    g.font = '13px Archivo, Arial, sans-serif';
    const x = (v) => margin.l + (v / xMax) * (w - margin.l - margin.r);
    const y = (v) => h - margin.b - (v / yMax) * (h - margin.t - margin.b);
    return { g, x, y, w, h };
  }

  function axes({ g, x, y, w }, xTicks, yTicks, xLabel, yLabel, fmtX, fmtY) {
    g.fillStyle = SOFT;
    g.textBaseline = 'top';
    xTicks.forEach((v, i) => {
      g.textAlign = i === xTicks.length - 1 ? 'right' : i ? 'center' : 'left';
      g.fillText(fmtX(v), i === xTicks.length - 1 ? w : x(v), y(0) + 7);
    });
    g.textAlign = 'center';
    g.fillText(xLabel, (x(0) + w) / 2, y(0) + 25);
    g.textAlign = 'right';
    g.textBaseline = 'middle';
    yTicks.forEach((v) => g.fillText(fmtY(v), x(0) - 7, y(v)));
    g.textAlign = 'left';
    g.textBaseline = 'top';
    g.fillText(yLabel, 0, 0);
    g.strokeStyle = LINE;
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x(0), y(0));
    g.lineTo(w, y(0));
    g.stroke();
  }

  function drawMap() {
    const p = plot('map', MASS_MAX, 1, { l: 34, r: 0, t: 24, b: 44 });
    const { g, x, y } = p;
    const nx = 64, ny = 48, cut = threshold();
    const value = [];
    for (let j = 0; j <= ny; j++) {
      value.push([]);
      for (let i = 0; i <= nx; i++) value[j].push(net.predict(scale((i / nx) * MASS_MAX, j / ny)));
    }
    /* Divergente: azul (fondo), gris neutro, rojo (señal). */
    const mix = (v) => {
      const t = Math.abs(v - 0.5) * 2;
      const pole = v > 0.5 ? [250, 190, 172] : [190, 203, 252];
      return `rgb(${[240, 240, 242].map((n, k) => Math.round(n + (pole[k] - n) * t))})`;
    };
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const x0 = x((i / nx) * MASS_MAX), x1 = x(((i + 1) / nx) * MASS_MAX);
        const y0 = y((j + 1) / ny), y1 = y(j / ny);
        g.fillStyle = mix((value[j][i] + value[j + 1][i] + value[j][i + 1] + value[j + 1][i + 1]) / 4);
        g.fillRect(x0, y0, x1 - x0 + 0.6, y1 - y0 + 0.6);
      }
    }
    train.forEach((d) => {
      g.fillStyle = d.y ? RED : BLUE;
      g.beginPath();
      if (d.y) g.arc(x(d.m), y(d.t), 2.6, 0, 7);
      else g.rect(x(d.m) - 2.1, y(d.t) - 2.1, 4.2, 4.2);
      g.fill();
    });
    /* Contorno del corte: interpolación lineal en cada celda (marching squares). */
    g.strokeStyle = INK;
    g.lineWidth = 2.5;
    g.lineCap = 'round';
    g.beginPath();
    for (let j = 0; j < ny; j++) {
      for (let i = 0; i < nx; i++) {
        const corners = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
        const hits = [];
        corners.forEach((a, k) => {
          const b = corners[(k + 1) % 4];
          const va = value[a[1]][a[0]] - cut, vb = value[b[1]][b[0]] - cut;
          if ((va < 0) === (vb < 0)) return;
          const f = va / (va - vb);
          hits.push([x(((a[0] + (b[0] - a[0]) * f) / nx) * MASS_MAX), y((a[1] + (b[1] - a[1]) * f) / ny)]);
        });
        for (let k = 0; k + 1 < hits.length; k += 2) {
          g.moveTo(...hits[k]);
          g.lineTo(...hits[k + 1]);
        }
      }
    }
    g.stroke();
    axes(p, [0, 50, 100, 150, 200], [0, 0.5, 1], 'Masa del jet (GeV)', 'Subestructura τ21', String, (v) => es(v, 1));
  }

  function drawMass() {
    const cut = threshold();
    const s = new Float64Array(BINS), b = new Float64Array(BINS);
    evalSet.forEach((d, i) => {
      if (scores[i] < cut) return;
      const k = Math.floor((d.m / MASS_MAX) * BINS);
      if (d.y) s[k] += EXPECTED.s / nS; else b[k] += EXPECTED.b / nB;
    });
    const top = Math.max(10, ...s.map((v, i) => v + b[i]));
    const step = [5, 10, 20, 50, 100, 200, 500].find((v) => top / v <= 3.5) || 500;
    const ticks = [];
    for (let v = 0; v <= top; v += step) ticks.push(v);
    const p = plot('mass', MASS_MAX, top * 1.04, { l: 34, r: 0, t: 24, b: 44 });
    const { g, x, y } = p;
    const bw = x(MASS_MAX / BINS) - x(0) - 1.5;
    for (let k = 0; k < BINS; k++) {
      const x0 = x((k * MASS_MAX) / BINS);
      g.fillStyle = BLUE;
      g.fillRect(x0, y(b[k]), bw, y(0) - y(b[k]));
      g.fillStyle = RED;
      g.fillRect(x0, y(b[k] + s[k]), bw, y(b[k]) - y(b[k] + s[k]));
    }
    axes(p, [0, 50, 100, 150, 200], ticks, 'Masa del jet (GeV)', 'Jets por cada 5 GeV', String, String);
  }

  function drawRoc(effS, effB) {
    const p = plot('roc', 1, 1, { l: 46, r: 6, t: 24, b: 44 });
    const { g, x, y } = p;
    const pct = (v) => `${Math.round(v * 100)} %`;
    axes(p, [0, 0.5, 1], [0, 0.5, 1], 'Fondo aceptado', 'Señal aceptada', pct, pct);
    g.setLineDash([4, 4]);
    g.beginPath();
    g.moveTo(x(0), y(0));
    g.lineTo(x(1), y(1));
    g.stroke();
    g.setLineDash([]);
    g.strokeStyle = BLUE;
    g.lineWidth = 2.5;
    g.lineJoin = 'round';
    g.beginPath();
    curve.points.forEach((q, i) => (i ? g.lineTo(x(q.fpr), y(q.tpr)) : g.moveTo(x(q.fpr), y(q.tpr))));
    g.stroke();
    g.beginPath();
    g.arc(x(effB), y(effS), 6.5, 0, 7);
    g.fillStyle = INK;
    g.fill();
    g.strokeStyle = '#fff';
    g.lineWidth = 2;
    g.stroke();
  }

  function render() {
    const cut = threshold();
    let s = 0, b = 0;
    scores.forEach((v, i) => { if (v >= cut) { if (labels[i]) s++; else b++; } });
    const effS = s / nS, effB = b / nB;
    $('cutValue').textContent = es(cut, 2);
    $('epoch').textContent = `Época ${epoch} de ${MAX_EPOCHS}`;
    $('loss').textContent = loss === null ? 'Sin entrenar' : `Pérdida ${es(loss, 3)}`;
    $('effS').textContent = `${es(effS * 100, 0)} %`;
    $('rejB').textContent = `${es((1 - effB) * 100, 1)} %`;
    $('auc').textContent = es(curve.auc, 3);
    /* Con muy pocos jets de fondo la estimación deja de ser fiable. */
    $('signif').textContent = b < 10 ? 'Fondo insuficiente' : es((effS * EXPECTED.s) / Math.sqrt(effB * EXPECTED.b), 1);
    drawMap();
    drawMass();
    drawRoc(effS, effB);
  }

  function setRunning(on) {
    running = on;
    $('train').textContent = on ? 'Pausar' : epoch >= MAX_EPOCHS ? 'Entrenar otra vez' : 'Entrenar';
    if (on) requestAnimationFrame(tick);
  }

  let queued = false;
  function tick() {
    if (queued || !running) return;
    queued = true;
    loss = net.epoch(train, Number($('rate').value), r);
    epoch++;
    evaluate();
    render();
    if (epoch >= MAX_EPOCHS) setRunning(false);
    setTimeout(() => { queued = false; if (running) requestAnimationFrame(tick); }, 40);
  }

  $('train').addEventListener('click', () => {
    autoStarted = true;
    if (!running && epoch >= MAX_EPOCHS) reset();
    setRunning(!running);
  });
  $('reset').addEventListener('click', () => { autoStarted = true; reset(); setRunning(false); });
  $('neurons').addEventListener('change', () => { autoStarted = true; reset(); setRunning(true); });
  $('threshold').addEventListener('input', render);

  reset();
  setRunning(false);
  new ResizeObserver(render).observe($('map'));
  if (document.fonts) document.fonts.ready.then(render);

  /* Arranca al llegar al laboratorio y se detiene al salir, para no gastar batería. */
  const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let resume = false;
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) {
      if ((!autoStarted && !calm) || resume) { autoStarted = true; resume = false; setRunning(true); }
    } else if (running) {
      resume = true;
      setRunning(false);
    }
  }).observe($('map'));

  $('copy').addEventListener('click', async () => {
    const button = $('copy');
    try {
      await navigator.clipboard.writeText($('python').textContent);
      button.textContent = 'Copiado';
    } catch {
      getSelection().selectAllChildren($('python'));
      button.textContent = 'Seleccionado: pulsa Ctrl+C';
    }
    setTimeout(() => { button.textContent = 'Copiar código'; }, 2500);
  });
})();
