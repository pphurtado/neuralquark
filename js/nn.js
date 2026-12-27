/* Red neuronal mínima (perceptrón multicapa) y generador de jets de juguete. Sin dependencias. */
(function (root) {
  'use strict';

  /** Generador pseudoaleatorio reproducible (mulberry32). */
  function rng(seed) {
    let a = seed >>> 0;
    const next = () => {
      a = (a + 0x6d2b79f5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    next.normal = (mu = 0, sd = 1) =>
      mu + sd * Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next());
    return next;
  }

  const MASS_MAX = 200;

  /**
   * Un jet de juguete. Señal: bosón W (masa cercana a 80 GeV, dos núcleos, tau21 bajo).
   * Fondo: QCD (masa decreciente, un núcleo, tau21 alto).
   */
  function jet(r, signal) {
    for (;;) {
      const m = signal ? r.normal(80.4, 9) : 12 - 55 * Math.log(1 - r());
      const t = signal ? r.normal(0.34, 0.1) : r.normal(0.58, 0.14);
      if (m > 0 && m < MASS_MAX && t > 0 && t < 1) return { m, t, y: signal ? 1 : 0 };
    }
  }

  function sample(r, nSignal, nBackground) {
    const out = [];
    for (let i = 0; i < nSignal; i++) out.push(jet(r, true));
    for (let i = 0; i < nBackground; i++) out.push(jet(r, false));
    return out;
  }

  /** Lleva masa y tau21 a un rango aproximado de -2 a 2. */
  const scale = (m, t) => [(m / MASS_MAX) * 4 - 2, t * 4 - 2];

  /** Red densa con activación tanh, salida sigmoide, entropía cruzada y Adam. */
  class Network {
    constructor(sizes, seed = 1) {
      const r = rng(seed);
      this.sizes = sizes;
      this.step = 0;
      this.layers = sizes.slice(1).map((nOut, l) => {
        const nIn = sizes[l];
        const w = Float64Array.from({ length: nIn * nOut }, () => r.normal(0, Math.sqrt(2 / (nIn + nOut))));
        const zeros = (n) => new Float64Array(n);
        return {
          nIn, nOut, w, b: zeros(nOut), out: zeros(nOut), delta: zeros(nOut),
          gw: zeros(w.length), gb: zeros(nOut),
          mw: zeros(w.length), vw: zeros(w.length), mb: zeros(nOut), vb: zeros(nOut)
        };
      });
    }

    predict(x) {
      const last = this.layers.length - 1;
      let input = x;
      this.layers.forEach((L, l) => {
        for (let j = 0; j < L.nOut; j++) {
          let z = L.b[j];
          for (let i = 0; i < L.nIn; i++) z += L.w[j * L.nIn + i] * input[i];
          L.out[j] = l === last ? 1 / (1 + Math.exp(-z)) : Math.tanh(z);
        }
        input = L.out;
      });
      return input[0];
    }

    /** Propagación hacia atrás: acumula el gradiente de un ejemplo y devuelve su pérdida. */
    accumulate(x, y) {
      const p = this.predict(x);
      const last = this.layers.length - 1;
      for (let l = last; l >= 0; l--) {
        const L = this.layers[l];
        const input = l ? this.layers[l - 1].out : x;
        for (let j = 0; j < L.nOut; j++) {
          if (l === last) {
            L.delta[j] = p - y;
          } else {
            const N = this.layers[l + 1];
            let s = 0;
            for (let k = 0; k < N.nOut; k++) s += N.w[k * N.nIn + j] * N.delta[k];
            L.delta[j] = s * (1 - L.out[j] * L.out[j]);
          }
          L.gb[j] += L.delta[j];
          for (let i = 0; i < L.nIn; i++) L.gw[j * L.nIn + i] += L.delta[j] * input[i];
        }
      }
      const q = Math.min(Math.max(p, 1e-12), 1 - 1e-12);
      return -(y * Math.log(q) + (1 - y) * Math.log(1 - q));
    }

    applyGradient(n, lr) {
      this.step++;
      const c1 = 1 - Math.pow(0.9, this.step);
      const c2 = 1 - Math.pow(0.999, this.step);
      const adam = (p, g, m, v) => {
        for (let i = 0; i < p.length; i++) {
          const d = g[i] / n;
          m[i] = 0.9 * m[i] + 0.1 * d;
          v[i] = 0.999 * v[i] + 0.001 * d * d;
          p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8);
          g[i] = 0;
        }
      };
      for (const L of this.layers) {
        adam(L.w, L.gw, L.mw, L.vw);
        adam(L.b, L.gb, L.mb, L.vb);
      }
    }

    /** Una pasada completa por los datos en orden aleatorio. Devuelve la pérdida media. */
    epoch(data, lr, r, batch = 32) {
      const order = data.map((_, i) => i);
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(r() * (i + 1));
        [order[i], order[j]] = [order[j], order[i]];
      }
      let loss = 0;
      for (let s = 0; s < order.length; s += batch) {
        const part = order.slice(s, s + batch);
        for (const i of part) loss += this.accumulate(scale(data[i].m, data[i].t), data[i].y);
        this.applyGradient(part.length, lr);
      }
      return loss / data.length;
    }
  }

  /** Curva ROC y área bajo la curva, agrupando las puntuaciones empatadas. */
  function roc(scores, labels) {
    const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
    const P = labels.reduce((a, b) => a + b, 0);
    const N = labels.length - P;
    const points = [{ fpr: 0, tpr: 0 }];
    let tp = 0, fp = 0, auc = 0;
    for (let i = 0; i < order.length;) {
      const s = scores[order[i]];
      while (i < order.length && scores[order[i]] === s) {
        if (labels[order[i]]) tp++; else fp++;
        i++;
      }
      const prev = points[points.length - 1];
      const now = { fpr: fp / N, tpr: tp / P };
      auc += (now.fpr - prev.fpr) * (now.tpr + prev.tpr) / 2;
      points.push(now);
    }
    return { points, auc };
  }

  const api = { rng, sample, scale, Network, roc, MASS_MAX };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.NQ = api;
})(typeof window !== 'undefined' ? window : globalThis);
