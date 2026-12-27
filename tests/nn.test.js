const test = require('node:test');
const assert = require('node:assert/strict');
const { rng, sample, scale, Network, roc } = require('../js/nn.js');

test('el gradiente analítico coincide con diferencias finitas', () => {
  const net = new Network([2, 5, 4, 1], 3);
  const x = [0.4, -0.7];
  const h = 1e-6;
  net.accumulate(x, 1);
  const grads = net.layers.map((L) => [Float64Array.from(L.gw), Float64Array.from(L.gb)]);
  const loss = () => -Math.log(net.predict(x));
  net.layers.forEach((L, l) => {
    [L.w, L.b].forEach((params, k) => {
      for (let i = 0; i < params.length; i++) {
        const p0 = params[i];
        params[i] = p0 + h; const up = loss();
        params[i] = p0 - h; const down = loss();
        params[i] = p0;
        assert.ok(Math.abs((up - down) / (2 * h) - grads[l][k][i]) < 1e-6);
      }
    });
  });
});

test('el AUC es correcto en casos conocidos', () => {
  assert.equal(roc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]).auc, 1);
  assert.equal(roc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]).auc, 0);
  assert.equal(roc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]).auc, 0.5);
});

test('la red aprende a separar jets W de QCD', () => {
  const r = rng(7);
  const train = sample(r, 500, 500);
  const val = sample(r, 1000, 1000);
  const net = new Network([2, 8, 8, 1], 1);
  for (let i = 0; i < 60; i++) net.epoch(train, 0.01, r);
  const { auc } = roc(val.map((d) => net.predict(scale(d.m, d.t))), val.map((d) => d.y));
  assert.ok(auc > 0.93, `AUC = ${auc}`);
});
