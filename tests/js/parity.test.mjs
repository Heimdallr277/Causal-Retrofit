// Parity test: the browser sandbox must reproduce the Python reference implementation.
// Run: node tests/js/parity.test.mjs   (exit code 1 on failure)
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { Sandbox, STRATEGIES, logisticNoise } from "../../site/assets/js/sandbox-core.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const data = JSON.parse(readFileSync(path.join(root, "site/data/sandbox.json"), "utf8"));
const fx = JSON.parse(readFileSync(path.join(root, "tests/js/parity_fixture.json"), "utf8"));

let failures = 0, checks = 0;
const check = (cond, msg) => { checks++; if (!cond) { failures++; console.error("FAIL:", msg); } };

const noise = logisticNoise(data.n, fx.reps, data.noise_seed);
fx.noise_check.e1_first5.forEach((v, i) => check(Math.abs(noise.E1[0][i] - v) < 1e-12, `noise e1[${i}]`));
check(Math.abs(noise.E2[fx.reps - 1][data.n - 1] - fx.noise_check.e2_last) < 1e-12, "noise e2 last");

for (const c of fx.cases) {
  const sb = new Sandbox(data, c.theta, c.delta);
  for (const s of STRATEGIES) {
    const z = sb.fill(sb.order(s, c.budget), c.budget);
    const treated = [];
    z.forEach((v, i) => { if (v === 1) treated.push(i); });
    const ref = c.strategies[s];
    check(JSON.stringify(treated) === JSON.stringify(ref.treated), `allocation ${s} theta=${c.theta} delta=${c.delta}`);
    const ev = sb.evaluate(z, noise);
    for (const k of ["incremental", "incremental_low", "incremental_untreated", "spent"]) {
      check(Math.abs(ev[k] - ref[k]) < 1e-9, `${k} ${s} theta=${c.theta}: js=${ev[k]} py=${ref[k]}`);
    }
  }
}
console.log(`sandbox parity: ${checks - failures}/${checks} checks passed`);
process.exit(failures ? 1 : 0);
