// Browser sandbox core: the CausalRetrofit structural model for a 300-household neighborhood.


export const STRATEGIES = ["random", "needs", "degree", "response", "cate", "network"];

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function logisticNoise(n, reps, seed) {
  const g = mulberry32(seed);
  const E1 = [], E2 = [];
  for (let r = 0; r < reps; r++) {
    for (const arr of [E1, E2]) {
      const row = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        let u = g();
        u = Math.min(Math.max(u, 1e-12), 1 - 1e-12);
        row[i] = Math.log(u) - Math.log1p(-u);
      }
      arr.push(row);
    }
  }
  return { E1, E2 };
}

export function randomOrder(n, seed) {
  const g = mulberry32(seed);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(g() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  return order;
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

export class Sandbox {
  constructor(data, theta, delta) {
    this.d = data;
    this.n = data.eta1.length;
    this.nbrs = data.neighbors;
    this.deg = this.nbrs.map((v) => v.length);
    this.invDeg = this.deg.map((k) => (k > 0 ? 1 / k : 0));
    this.cost = data.cost;
    this.theta = theta;
    this.delta = delta;
    this.costMean = this.cost.reduce((s, c) => s + c, 0) / this.n;
    this.costMin = Math.min(...this.cost);
  }

  outcome(z, e1, e2, out = null) {
    const { n, nbrs, d } = this;
    const y1 = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (const j of nbrs[i]) s += z[j];
      s *= this.invDeg[i];
      y1[i] = d.eta1[i] + d.tau[i] * z[i] + this.theta * s + e1[i] > 0 ? 1 : 0;
    }
    const y = out || new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      if (y1[i]) { y[i] = 1; continue; }
      let m = 0;
      for (const j of nbrs[i]) m += y1[j];
      y[i] = d.eta2[i] + this.delta * m + e2[i] > 0 ? 1 : 0;
    }
    return { y, y1 };
  }

  meanfieldValue(z) {
    const { n, nbrs, d } = this;
    const p1 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (const j of nbrs[i]) s += z[j];
      p1[i] = sigmoid(d.eta1[i] + d.tau[i] * z[i] + this.theta * s * this.invDeg[i]);
    }
    let total = 0;
    for (let i = 0; i < n; i++) {
      let em = 0;
      for (const j of nbrs[i]) em += p1[j];
      total += p1[i] + (1 - p1[i]) * sigmoid(d.eta2[i] + this.delta * em);
    }
    return total;
  }

  scores(strategy) {
    const { n, d, cost } = this;
    const s = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (strategy === "needs") s[i] = d.heat_demand[i] - d.income[i];
      else if (strategy === "degree") s[i] = this.deg[i];
      else if (strategy === "response") s[i] = sigmoid(d.eta1[i] + d.tau[i]) / cost[i];
      else if (strategy === "cate") s[i] = (sigmoid(d.eta1[i] + d.tau[i]) - sigmoid(d.eta1[i])) / cost[i];
    }
    return s;
  }

  order(strategy, budget) {
    if (strategy === "random") return randomOrder(this.n, this.d.random_order_seed);
    if (strategy === "network") return this.greedy(budget);
    const s = this.scores(strategy);
    const r12 = (v) => Math.round(v * 1e12) / 1e12;
    return Array.from({ length: this.n }, (_, i) => i).sort((a, b) => r12(s[b]) - r12(s[a]) || a - b);
  }

  greedy(budget) {
    const { n, cost } = this;
    const z = new Float64Array(n);
    let spent = 0;
    const order = [];
    let base = this.meanfieldValue(z);
    for (;;) {
      let best = -1, bestRatio = -Infinity, bestVal = base;
      for (let j = 0; j < n; j++) {
        if (z[j] === 1 || spent + cost[j] > budget + 1e-9) continue;
        z[j] = 1;
        const v = this.meanfieldValue(z);
        z[j] = 0;
        const ratio = (v - base) / cost[j];
        if (ratio > bestRatio) { best = j; bestRatio = ratio; bestVal = v; }
      }
      if (best < 0 || bestRatio <= 0) break;
      z[best] = 1;
      spent += cost[best];
      base = bestVal;
      order.push(best);
    }
    for (let i = 0; i < n; i++) if (z[i] === 0) order.push(i);
    return order;
  }

  fill(order, budget) {
    const z = new Float64Array(this.n);
    let rem = budget;
    for (const i of order) {
      if (this.cost[i] <= rem + 1e-9) { z[i] = 1; rem -= this.cost[i]; }
      if (rem < this.costMin) break;
    }
    return z;
  }

  evaluate(z, noise) {
    const { E1, E2 } = noise;
    const reps = E1.length, n = this.n, low = this.d.low_income;
    let inc = 0, incLow = 0, incUntr = 0;
    const zero = new Float64Array(n);
    const ya = new Uint8Array(n), yb = new Uint8Array(n);
    for (let r = 0; r < reps; r++) {
      this.outcome(z, E1[r], E2[r], ya);
      this.outcome(zero, E1[r], E2[r], yb);
      for (let i = 0; i < n; i++) {
        const dlt = ya[i] - yb[i];
        if (!dlt) continue;
        inc += dlt;
        if (low[i]) incLow += dlt;
        if (z[i] === 0) incUntr += dlt;
      }
    }
    let nTreated = 0, spent = 0;
    for (let i = 0; i < n; i++) if (z[i] === 1) { nTreated++; spent += this.cost[i]; }
    return { incremental: inc / reps, incremental_low: incLow / reps, incremental_untreated: incUntr / reps,
             n_treated: nTreated, spent };
  }

  // Classify every household in one realization (error draw r) for the network picture.
  realization(z, noise, r = 0) {
    const a = this.outcome(z, noise.E1[r], noise.E2[r]);
    const ya = Uint8Array.from(a.y);
    const b = this.outcome(new Float64Array(this.n), noise.E1[r], noise.E2[r]);
    const cls = new Array(this.n);
    for (let i = 0; i < this.n; i++) {
      if (b.y[i]) cls[i] = "baseline";              // would adopt without the program
      else if (ya[i] && z[i] === 1) cls[i] = "direct";     // voucher household adopts because of program
      else if (ya[i]) cls[i] = "spillover";               // untreated household adopts because of program
      else cls[i] = "none";
    }
    return cls;
  }
}
