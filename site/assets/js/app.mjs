// CausalRetrofit research explorer.
// Data: data/results.json (experiment outputs) and the live model in sandbox-core.mjs.
import { Sandbox, logisticNoise, STRATEGIES } from "./sandbox-core.mjs";

const d3 = window.d3;
d3.formatDefaultLocale({ decimal: ".", thousands: ",", grouping: [3], currency: ["$", ""], minus: "-" });  // ASCII hyphen as minus sign
export const REPO_URL = "https://github.com/Heimdallr277/Causal-Retrofit";
const C = {
  blue: "#6d8fa8", blueD: "#4c7795", sage: "#8fa99b", sageD: "#5b7a6a", yellow: "#dcc184", yellowD: "#886e2c",
  rose: "#b88c82", roseD: "#966257", gray: "#a7b0b8", grayD: "#6b7682", grayL: "#d9dee3",
  ink: "#1e2a33", ink2: "#4f5d69", ink3: "#7b8792", rule: "#dfe4e9", cool: "#f3f5f7", none: "#eef1f4",
};
const HUE = { blue: [C.blue, C.blueD], sage: [C.sage, C.sageD], yellow: [C.yellow, C.yellowD], rose: [C.rose, C.roseD],
  gray: [C.gray, C.grayD], ink: [C.ink, C.ink] };
const POLICY = {
  oracle: ["Full-information oracle", "Oracle", "ink"], network: ["Network-aware model", "Network-aware", "blue"],
  direct_param: ["Direct-effect model", "Direct-effect model", "sage"], cate: ["CATE", "CATE", "yellow"],
  needs: ["Needs-based", "Needs", "gray"], response: ["Response prediction", "Response", "gray"],
  degree: ["Degree centrality", "Degree", "rose"], random: ["Random", "Random", "gray"],
};
const TOPO = { spatial: "Spatial blocks", sbm: "Stochastic block", small_world: "Small world", scale_free: "Scale-free",
  erdos_renyi: "Erdős-Rényi" };
const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "-" : d3.format(`,.${d}f`)(v));
const pctLabel = (v) => fmt(v, (v > 0 && v < 0.5) || (v >= 99.5 && v < 100) ? 1 : 0);
const pp = (v, d = 1) => `${v >= 0 ? "+" : "-"}${fmt(Math.abs(100 * v), d)} pp`;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

async function loadJSON(name) {
  if (window.__CR_DATA__ && window.__CR_DATA__[name]) return window.__CR_DATA__[name];
  const r = await fetch(`data/${name}.json`);
  if (!r.ok) throw new Error(`Could not load data/${name}.json (${r.status}). Serve the site over HTTP, e.g. python -m http.server.`);
  return r.json();
}

// ------------------------------------------------------------------ tooltip
const tip = document.getElementById("tooltip");
function showTip(html, ev) {
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 14, r = tip.getBoundingClientRect();
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + r.width > window.innerWidth - 8) x = Math.max(8, ev.clientX - r.width - pad);
  if (y + r.height > window.innerHeight - 8) y = Math.max(8, ev.clientY - r.height - pad);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
const hideTip = () => { tip.hidden = true; };
function hover(sel, html) {
  sel.style("cursor", "default")
    .on("mousemove", (ev, d) => showTip(html(d), ev))
    .on("mouseleave", hideTip);
}

// ------------------------------------------------------------------ chart scaffolding
const renderers = [];
function register(fn) { renderers.push(fn); fn(); }
let lastWidth = window.innerWidth;
window.addEventListener("resize", (() => { let t; return () => { clearTimeout(t); t = setTimeout(() => {
  if (Math.abs(window.innerWidth - lastWidth) < 2) return; lastWidth = window.innerWidth; renderers.forEach((f) => f()); }, 150); }; })());

const nodeOf = (el) => (typeof el === "string" ? document.getElementById(el) : el);
const narrow = (el) => nodeOf(el).clientWidth < 520;
let clipCount = 0;
function frame(el, height, m) {
  const node = nodeOf(el);
  node.innerHTML = "";
  const width = Math.max(280, node.clientWidth);
  const svg = d3.select(node).append("svg").attr("viewBox", `0 0 ${width} ${height}`).attr("width", width).attr("height", height);
  const g = svg.append("g").attr("transform", `translate(${m.l},${m.t})`);
  const w = width - m.l - m.r, h = height - m.t - m.b;
  const id = `clip-${++clipCount}`;
  svg.append("defs").append("clipPath").attr("id", id).append("rect").attr("x", -1).attr("y", -8).attr("width", w + 2).attr("height", h + 16);
  return { svg, g, w, h, width, clip: `url(#${id})` };
}
function wrapText(text, maxChars) {
  const words = String(text).split(" "), lines = [""];
  for (const w of words) {
    if ((lines[lines.length - 1] + " " + w).trim().length > maxChars && lines[lines.length - 1]) lines.push(w);
    else lines[lines.length - 1] = (lines[lines.length - 1] + " " + w).trim();
  }
  return lines;
}
const tickCount = (w, want) => Math.max(2, Math.min(want, Math.floor(w / 64)));
function xAxis(g, x, h, title, ticks = 5, f = null, w = null) {
  const width = w ?? (x.range ? x.range()[1] : 300);
  const n = tickCount(width, ticks);
  g.append("g").attr("class", "grid").attr("transform", `translate(0,${h})`).call(d3.axisBottom(x).ticks(n).tickSize(-h).tickFormat(""));
  g.append("g").attr("class", "axis").attr("transform", `translate(0,${h})`).call(d3.axisBottom(x).ticks(n).tickFormat(f).tickSizeOuter(0));
  if (title) {
    const t = g.append("text").attr("class", "axis-title").attr("x", 0).attr("y", h + 34);
    let lines = wrapText(title, Math.max(16, Math.floor(width / 7)));
    if (lines.length > 2) { t.style("font-size", "10px"); lines = wrapText(title, Math.max(16, Math.floor(width / 6))); }
    lines.slice(0, 2).forEach((ln, i) => t.append("tspan").attr("x", 0).attr("dy", i ? 13 : 0).text(ln));
  }
}
function yAxis(g, y, w, title, ticks = 5, f = null) {
  g.append("g").attr("class", "grid").call(d3.axisLeft(y).ticks(ticks).tickSize(-w).tickFormat(""));
  g.append("g").attr("class", "axis").call(d3.axisLeft(y).ticks(ticks).tickFormat(f).tickSizeOuter(0));
  if (title) g.append("text").attr("class", "axis-title").attr("x", -2).attr("y", -12).text(title);
}
function rowLabel(sel, text, maxPx, y0 = 0) {
  const lines = wrapText(text, Math.max(10, Math.floor(maxPx / 6.6)));
  const t = sel.append("text").attr("class", "lbl").attr("text-anchor", "end").attr("y", y0 - (lines.length - 1) * 7);
  lines.forEach((ln, i) => t.append("tspan").attr("x", -10).attr("dy", i ? 14 : 4).text(ln));
}
function segmented(containerId, options, initial, onChange, label = null) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  if (label) { const s = document.createElement("span"); s.className = "group-label"; s.textContent = label; box.appendChild(s); }
  let current = initial;
  for (const [value, text] of options) {
    const b = document.createElement("button");
    b.className = "seg"; b.type = "button"; b.textContent = text; b.dataset.value = value;
    b.setAttribute("aria-pressed", String(value === initial));
    b.addEventListener("click", () => {
      current = value;
      box.querySelectorAll(".seg").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.value === String(value))));
      onChange(value);
    });
    box.appendChild(b);
  }
  return () => current;
}
function table(el, columns, rows) {
  const node = document.getElementById(el);
  const head = columns.map((c) => `<th scope="col">${c[0]}</th>`).join("");
  const body = rows.map((r) => `<tr>${columns.map((c) => `<td>${c[1](r)}</td>`).join("")}</tr>`).join("");
  node.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}
// value label beside an interval, kept inside the drawing area
function placeValue(row, d, x, w, mr, yMid = 0) {
  const text = d.valueText;
  if (!text) return;
  const tw = text.length * 7;
  const right = x(Math.min(d.hi, x.domain()[1])) + 8;
  const left = x(Math.max(d.lo, x.domain()[0])) - 8;
  let ax = right, anchor = "start", dy = yMid + 4;
  if (right + tw > w + mr - 2) {
    if (left - tw >= 0) { ax = left; anchor = "end"; } else { ax = Math.min(Math.max(x(d.est), tw / 2), w - tw / 2); anchor = "middle"; dy = yMid - 11; }
  }
  row.append("text").attr("class", "lbl").attr("x", ax).attr("y", dy).attr("text-anchor", anchor).text(text);
}
// interval with arrowheads where it leaves the plotting range
function drawInterval(row, d, x, color, width = 3) {
  const [d0, d1] = x.domain();
  const lo = Math.max(d.lo, d0), hi = Math.min(d.hi, d1);
  row.append("line").attr("x1", x(lo)).attr("x2", x(hi)).attr("stroke", color).attr("stroke-width", width).attr("stroke-linecap", d.lo < d0 || d.hi > d1 ? "butt" : "round");
  const arrow = (xx, dir) => row.append("path").attr("d", `M${xx},0 l${-dir * 7},-4.5 l0,9 z`).attr("fill", color);
  if (d.lo < d0) arrow(x(d0) - 1, -1);
  if (d.hi > d1) arrow(x(d1) + 1, 1);
}

// Horizontal interval chart: rows {label, est, lo, hi, hue, valueText, band:[lo,hi], hollow}
function intervalChart(el, rows, { domain, title, labelWidth = 190, rowH = 52, zero = 0, tipFn }) {
  const node = nodeOf(el);
  labelWidth = Math.min(labelWidth, Math.round(node.clientWidth * 0.38));
  const longest = d3.max(rows, (r) => (r.valueText || "").length) || 0;
  const maxLines = d3.max(rows, (r) => wrapText(r.label, Math.max(10, Math.floor((labelWidth - 14) / 6.6))).length);
  rowH = Math.max(rowH, maxLines * 14 + 24);
  const m = { l: labelWidth, r: node.clientWidth < 380 ? 14 : Math.min(96, 12 + 7 * longest), t: 8, b: 52 };
  const { g, w, h, clip } = frame(el, rows.length * rowH + m.t + m.b, m);
  let dom = domain;
  if (!dom) {
    const lo = d3.min(rows, (r) => Math.min(r.lo, r.band ? r.band[0] : r.lo)), hi = d3.max(rows, (r) => Math.max(r.hi, r.band ? r.band[1] : r.hi));
    const pad = 0.08 * (hi - lo || 1);
    dom = [Math.min(lo - pad, zero ?? lo), Math.max(hi + pad, zero ?? hi)];
  }
  const x = d3.scaleLinear().domain(dom).range([0, w]).nice();
  const y = d3.scaleBand().domain(rows.map((r) => r.label)).range([0, h]).padding(0.38);
  xAxis(g, x, h, title, 5, null, w);
  if (zero != null && zero >= x.domain()[0] && zero <= x.domain()[1]) g.append("line").attr("x1", x(zero)).attr("x2", x(zero)).attr("y1", 0).attr("y2", h).attr("stroke", C.ink3).attr("stroke-width", 1);
  const row = g.selectAll(".row").data(rows).join("g").attr("transform", (d) => `translate(0,${y(d.label) + y.bandwidth() / 2})`);
  row.each(function (d) {
    const s = d3.select(this);
    rowLabel(s, d.label, labelWidth - 14);
    const body = s.append("g").attr("clip-path", clip);
    const [fill, stroke] = HUE[d.hue];
    if (d.band) body.append("line").attr("x1", x(d.band[0])).attr("x2", x(d.band[1])).attr("stroke", fill).attr("stroke-opacity", 0.45).attr("stroke-width", 12);
    drawInterval(body, d, x, stroke);
    body.append("circle").attr("cx", x(d.est)).attr("r", 6.5).attr("fill", d.hollow ? "#fff" : stroke).attr("stroke", stroke).attr("stroke-width", 2.2);
    placeValue(s, d, x, w, m.r);
  });
  row.append("rect").attr("x", -labelWidth).attr("y", -y.bandwidth() / 2).attr("width", w + labelWidth).attr("height", y.bandwidth()).attr("fill", "transparent")
    .call(hover, tipFn || ((d) => `<b>${d.label}</b><br>${d.valueText}`));
}
// labels at the right end of lines, pushed apart vertically
function endLabels(g, items, x0, minGap = 14, h = Infinity) {
  items.sort((a, b) => a[0] - b[0]);
  let last = -1e9;
  const ys = items.map(([yy]) => { const v = Math.max(yy, last + minGap); last = v; return v; });
  const over = ys.length ? ys[ys.length - 1] - (h - 4) : 0;
  items.forEach(([, lab], i) => g.append("text").attr("class", "lbl").attr("x", x0).attr("y", (over > 0 ? ys[i] - over : ys[i]) + 4).text(lab));
}

// ======================================================================== main
let K = null;
async function main() {
  document.getElementById("link-code").href = REPO_URL;
  const [R, SB] = await Promise.all([loadJSON("results"), loadJSON("sandbox")]);
  K = R.key;
  fillNumbers(K);
  findings(K);
  dag();
  empirical(R.empirical);
  e0(R.e0);
  s1(R.s1);
  s2(R.s2);
  s3(R.s3, R.s3_diffs, R.s3_missing);
  const noise = logisticNoise(SB.n, 60, SB.noise_seed);
  hero(SB, noise);
  sandbox(SB, noise);
  tocSpy();
}

function fillNumbers(k) {
  document.querySelectorAll("[data-k]").forEach((el) => {
    const [path, digits] = el.dataset.k.split("|");
    const v = path.split(".").reduce((o, p) => (o == null ? o : o[p]), k);
    if (typeof v === "number") el.textContent = fmt(v, +(digits ?? 1));
  });
}

// ------------------------------------------------------------------ findings
function findings(k) {
  const e = k.empirical, s3 = k.s3;
  const items = [
    ["emp", `+${fmt(e.spillover_rf_pp)} pp`, `Higher second-round take-up in villages whose first round defaulted to “buy” (SE ${fmt(e.spillover_rf_se_pp)} pp).`],
    ["emp", `γ = ${fmt(e.gamma_breakdown_sig_pp)} pp`, `Exclusion violation at which the IV ratio of ${fmt(e.beta, 3)} loses significance (${fmt(100 * e.gamma_breakdown_sig_share, 0)}% of the reduced form).`],
    ["syn", `${fmt(-k.s1.dim_pv_rel_bias_range_pct[0], 0)}-${fmt(-k.s1.dim_pv_rel_bias_range_pct[1], 0)}%`, "How far a household-randomized pilot understates adoptions per voucher when spillovers exist."],
    ["syn", `${fmt(100 * k.s2["null_confounded__naive_peer"].rejection_rate, 0)}%`, "Neighborhoods in which a peer regression finds influence where there is only homophily and shared shocks."],
    ["pol", `+${fmt(s3.network_gain_over_cate_pct, 0)}%`, `More incremental adoptions from network-aware than from CATE targeting (moderate spillovers, 10% budget).`],
  ];
  const tagName = { emp: ["tag-emp", "Empirical"], syn: ["tag-syn", "Synthetic ground truth"], pol: ["tag-pol", "Policy scenario"] };
  document.getElementById("findings-list").innerHTML = items.map(([t, num, text]) =>
    `<li><span class="tag ${tagName[t][0]}">${tagName[t][1]}</span><span class="finding-num">${num}</span><p class="finding-text">${text}</p></li>`).join("");
}

// ------------------------------------------------------------------ DAG
function dag() {
  const svg = d3.select("#dag");
  const caps = {
    direct: "Direct effect: the household's own voucher changes its own adoption.",
    info: "Information spillover: contacts' vouchers bring advice that raises adoption (one hop).",
    contagion: "Contagion: contacts who adopt early make later adoption more likely (two hops).",
    confound: "Homophily and shared shocks: similar or nearby households adopt together without influencing each other.",
  };
  const cap = document.getElementById("dag-cap");
  const base = cap.textContent;
  let active = null;
  const NODES = {
    Zi: ["Own voucher", "zᵢ", null], Zn: ["Contacts' vouchers", "zⱼ, j ∈ N(i)", null], S: ["Share treated", "Sᵢ", "sage"],
    Yj: ["Contacts adopt early", "Yⱼ⁽¹⁾", "yellow"], M: ["Adopting contacts", "Mᵢ", "yellow"], Y1: ["Year-1 adoption", "Yᵢ⁽¹⁾", "blue"],
    Y2: ["Year-2 adoption", "Yᵢ⁽²⁾", "yellow"], Y: ["Adoption", "Yᵢ = max(Y⁽¹⁾, Y⁽²⁾)", null], A: ["Attitude, shocks", "Aᵢ, u_b (unobserved)", "rose"],
  };
  const EDGES = [
    ["Zi", "Y1", "blue", "τ(x)", ["direct"]], ["Zn", "S", "sage", "", ["info"]], ["S", "Y1", "sage", "θ", ["info"]],
    ["Zn", "Yj", "yellow", "", ["contagion"]], ["Yj", "M", "yellow", "", ["contagion"]], ["M", "Y2", "yellow", "δ", ["contagion"]],
    ["Y1", "Y", "ink", "", ["direct", "info"]], ["Y2", "Y", "ink", "", ["contagion"]],
    ["A", "Y1", "rose", "", ["confound"], true], ["A", "M", "rose", "", ["confound"], true], ["A", "Y2", "rose", "", ["confound"], true],
  ];
  const nodePaths = { Zi: ["direct"], Y1: ["direct", "info", "confound"], Y: ["direct", "info", "contagion", "confound"], Zn: ["info", "contagion"],
    S: ["info"], Yj: ["contagion"], M: ["contagion", "confound"], Y2: ["contagion", "confound"], A: ["confound"] };
  const draw = () => {
    svg.selectAll("*").remove();
    const width = document.getElementById("dag").parentNode.clientWidth;
    const compact = width < 640;
    const defs = svg.append("defs");
    for (const h of ["blue", "sage", "yellow", "rose", "ink"]) {
      defs.append("marker").attr("id", `a-${h}`).attr("viewBox", "0 0 10 10").attr("refX", 9).attr("refY", 5).attr("markerWidth", 7).attr("markerHeight", 7)
        .attr("orient", "auto-start-reverse").append("path").attr("d", "M0,0L10,5L0,10z").attr("fill", HUE[h][1]);
    }
    if (!compact) {
      svg.attr("viewBox", "0 0 960 400");
      const W = 172, H = 60;
      const P = { Zi: [100, 340], Zn: [100, 190], S: [340, 190], Yj: [340, 50], M: [600, 50], Y1: [600, 340], Y2: [860, 50], Y: [860, 250], A: [600, 200] };
      const clip = (a, b) => { const dx = b[0] - a[0], dy = b[1] - a[1]; const t = Math.min((W / 2 + 6) / Math.abs(dx || 1e-9), (H / 2 + 6) / Math.abs(dy || 1e-9)); return [a[0] + t * dx, a[1] + t * dy]; };
      const edges = svg.append("g").selectAll("g").data(EDGES).join("g").attr("class", "edge").attr("data-paths", (e) => e[4].join(" "));
      edges.each(function ([a, b, hue, lab, , dashed]) {
        const p1 = clip(P[a], P[b]), p2 = clip(P[b], P[a]);
        const s = d3.select(this);
        s.append("line").attr("x1", p1[0]).attr("y1", p1[1]).attr("x2", p2[0]).attr("y2", p2[1]).attr("stroke", HUE[hue][1]).attr("stroke-width", 2)
          .attr("stroke-dasharray", dashed ? "6 5" : null).attr("marker-end", `url(#a-${hue})`);
        if (lab) s.append("text").attr("x", (p1[0] + p2[0]) / 2 + 8).attr("y", (p1[1] + p2[1]) / 2 - 8).attr("fill", HUE[hue][1])
          .attr("font-size", 15).attr("font-weight", 700).attr("font-family", "var(--serif)").attr("font-style", "italic").text(lab);
      });
      const nodes = svg.append("g").selectAll("g").data(Object.entries(NODES)).join("g").attr("class", "node")
        .attr("transform", ([k]) => `translate(${P[k][0] - W / 2},${P[k][1] - H / 2})`).attr("data-paths", ([k]) => nodePaths[k].join(" "));
      nodes.append("rect").attr("width", W).attr("height", H).attr("rx", 10).attr("fill", ([, v]) => (v[2] ? HUE[v[2]][0] : "#fff")).attr("fill-opacity", ([, v]) => (v[2] ? 0.3 : 1))
        .attr("stroke", ([, v]) => (v[2] ? HUE[v[2]][1] : C.ink2)).attr("stroke-width", 1.6).attr("stroke-dasharray", ([k]) => (k === "A" ? "6 5" : null));
      nodes.append("text").attr("x", W / 2).attr("y", 26).attr("text-anchor", "middle").attr("font-weight", 700).attr("font-size", 14.5).attr("fill", C.ink).text(([, v]) => v[0]);
      nodes.append("text").attr("x", W / 2).attr("y", 46).attr("text-anchor", "middle").attr("font-size", 12.5).attr("fill", C.ink2).attr("font-family", "var(--serif)").attr("font-style", "italic").text(([, v]) => v[1]);
    } else {
      // compact layout: one row per pathway
      const chains = [
        ["direct", "blue", ["Own voucher", "Year-1 adoption"], "τ(x)"],
        ["info", "sage", ["Contacts' vouchers", "Share treated", "Year-1 adoption"], "θ"],
        ["contagion", "yellow", ["Contacts' vouchers", "Contacts adopt early", "Adopting contacts", "Year-2 adoption"], "δ"],
        ["confound", "rose", ["Attitude, shocks", "Own and contacts' adoption"], ""],
      ];
      const Wv = 360, rowH = 92;
      svg.attr("viewBox", `0 0 ${Wv} ${chains.length * rowH + 6}`);
      chains.forEach(([path, hue, steps, sym], r) => {
        const gr = svg.append("g").attr("class", "edge node").attr("data-paths", path).attr("transform", `translate(0,${r * rowH + 6})`);
        gr.append("text").attr("x", 0).attr("y", 12).attr("font-size", 12).attr("font-weight", 700).attr("fill", HUE[hue][1])
          .text({ direct: "Direct effect", info: "Information spillover, one hop", contagion: "Contagion, two hops", confound: "Homophily and shared shocks" }[path] + (sym ? `  ${sym}` : ""));
        const n = steps.length, gap = 14, bw = (Wv - gap * (n - 1)) / n;
        steps.forEach((s, i) => {
          const x0 = i * (bw + gap);
          const last = i === n - 1;
          gr.append("rect").attr("x", x0).attr("y", 22).attr("width", bw).attr("height", 54).attr("rx", 8).attr("fill", last || i > 0 ? HUE[hue][0] : "#fff")
            .attr("fill-opacity", last || i > 0 ? 0.3 : 1).attr("stroke", HUE[hue][1]).attr("stroke-width", 1.4).attr("stroke-dasharray", path === "confound" && i === 0 ? "5 4" : null);
          const lines = wrapText(s, Math.max(8, Math.floor(bw / 6.6)));
          const t = gr.append("text").attr("text-anchor", "middle").attr("font-size", 11.5).attr("font-weight", 600).attr("fill", C.ink)
            .attr("y", 49 - (lines.length - 1) * 7);
          lines.forEach((ln, j) => t.append("tspan").attr("x", x0 + bw / 2).attr("dy", j ? 14 : 4).text(ln));
          if (!last) gr.append("line").attr("x1", x0 + bw + 1).attr("x2", x0 + bw + gap - 1).attr("y1", 49).attr("y2", 49).attr("stroke", HUE[hue][1]).attr("stroke-width", 2)
            .attr("stroke-dasharray", path === "confound" ? "4 3" : null).attr("marker-end", `url(#a-${hue})`);
        });
      });
    }
    svg.selectAll(".edge, .node").style("opacity", function () { return !active || this.dataset.paths.split(" ").includes(active) ? 1 : 0.15; });
  };
  document.querySelectorAll("#question .seg").forEach((b) => b.addEventListener("click", () => {
    active = active === b.dataset.path ? null : b.dataset.path;
    document.querySelectorAll("#question .seg").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.path === active)));
    svg.selectAll(".edge, .node").transition().duration(reduceMotion ? 0 : 250)
      .style("opacity", function () { return !active || this.dataset.paths.split(" ").includes(active) ? 1 : 0.15; });
    cap.textContent = active ? caps[active] : base;
  }));
  register(draw);
}

// ------------------------------------------------------------------ RQ1 empirical
function empirical(E) {
  const rep = E.replication, t = rep.target, w = E.weak_iv, ex = E.exclusion, tg = E.targeting;
  const ok = (a, b, tol = 5e-4) => (Math.abs(a - b) < tol ? '<span class="ok">matches</span>' : "differs");
  document.getElementById("rep-table").innerHTML = `<table class="rep-table"><thead><tr><th>Quantity</th><th>Reported</th><th>This repository</th><th></th></tr></thead><tbody>
    <tr><td>2SLS: village first-round take-up rate → own take-up</td><td>${fmt(t.beta, 3)}</td><td>${fmt(rep.beta, 4)}</td><td>${ok(rep.beta, t.beta)}</td></tr>
    <tr><td>Standard error (CR1, natural village)</td><td>${fmt(t.beta_se, 3)}</td><td>${fmt(rep.beta_se, 4)}</td><td>${ok(rep.beta_se, t.beta_se)}</td></tr>
    <tr><td>First stage: default → village take-up rate</td><td>${fmt(t.first_stage, 3)}</td><td>${fmt(rep.first_stage, 4)}</td><td>${ok(rep.first_stage, t.first_stage)}</td></tr>
    <tr><td>First-stage standard error</td><td>${fmt(t.first_stage_se, 3)}</td><td>${fmt(rep.first_stage_se, 4)}</td><td>${ok(rep.first_stage_se, t.first_stage_se)}</td></tr>
    <tr><td>Households (natural villages)</td><td>${fmt(t.n, 0)}</td><td>${fmt(rep.n, 0)} (${rep.n_clusters})</td><td>${rep.n === t.n ? '<span class="ok">matches</span>' : "differs"}</td></tr></tbody></table>`;
  const ef = E.effects;
  register(() => intervalChart("chart-emp-effects", [
    { label: "Own session was intensive (direct effect)", est: 100 * ef.direct_intensive.est, lo: 100 * ef.direct_intensive.ci_low, hi: 100 * ef.direct_intensive.ci_high, hue: "blue", valueText: pp(ef.direct_intensive.est) },
    { label: "Village's first round defaulted to buy (spillover)", est: 100 * ef.spillover_rf.est, lo: 100 * ef.spillover_rf.ci_low, hi: 100 * ef.spillover_rf.ci_high, hue: "sage", valueText: pp(ef.spillover_rf.est) },
  ], { title: "Percentage points of second-round take-up", labelWidth: 180,
       tipFn: (d) => `<b>${d.label}</b><br>${d.valueText}<br>95% CI [${fmt(d.lo)}, ${fmt(d.hi)}] pp` }));
  register(() => intervalChart("chart-emp-iv", [
    { label: "Conventional Wald", est: rep.beta, lo: w.wald_ci[0], hi: w.wald_ci[1], hue: "gray", hollow: true, valueText: `[${fmt(w.wald_ci[0], 2)}, ${fmt(w.wald_ci[1], 2)}]` },
    { label: `tF, critical value ${fmt(w.tf_critical_value, 2)}`, est: rep.beta, lo: w.tf_ci[0], hi: w.tf_ci[1], hue: "yellow", hollow: true, valueText: `[${fmt(w.tf_ci[0], 2)}, ${fmt(w.tf_ci[1], 2)}]` },
    { label: "Anderson-Rubin", est: rep.beta, lo: w.ar_ci[0], hi: w.ar_ci[1], hue: "blue", valueText: `[${fmt(w.ar_ci[0], 2)}, ${fmt(w.ar_ci[1], 2)}]` },
  ], { title: "β, response to the village's first-round take-up rate", labelWidth: 160,
       tipFn: (d) => `<b>${d.label}</b><br>estimate ${fmt(d.est, 3)}, 95% interval [${fmt(d.lo, 2)}, ${fmt(d.hi, 2)}]` }));
  document.getElementById("iv-cap").textContent = `First-stage F = ${fmt(w.first_stage_F_cluster, 1)}. The Anderson-Rubin set excludes zero (p = ${fmt(w.ar_p_zero, 3)}); the tF interval does not (|t| = ${fmt(w.t_ratio, 2)} < ${fmt(w.tf_critical_value, 2)}).`;

  // exclusion sensitivity with slider
  const S = E.sensitivity, rf = ef.spillover_rf.est, fs = rep.first_stage;
  const slider = document.getElementById("gamma"), out = document.getElementById("gamma-out");
  const interp = (g, key) => { const i = d3.bisector((d) => d.gamma).left(S, g); const a = S[Math.max(0, i - 1)], b = S[Math.min(S.length - 1, i)];
    if (a === b || b.gamma === a.gamma) return a[key]; const f = (g - a.gamma) / (b.gamma - a.gamma); return a[key] + f * (b[key] - a[key]); };
  const gs = 100 * ex.gamma_breakdown_significance, g0s = 100 * ex.gamma_breakdown_sign;
  const drawExcl = () => {
    const g0 = +slider.value;
    out.textContent = `${fmt(100 * g0, 2)} pp`;
    const m = { l: 46, r: 14, t: 26, b: 52 };
    const { g, w: W, h, clip } = frame("chart-emp-excl", 320, m);
    const x = d3.scaleLinear().domain(d3.extent(S, (d) => 100 * d.gamma)).range([0, W]);
    const y = d3.scaleLinear().domain([-1.2, 2.6]).range([h, 0]);
    xAxis(g, x, h, "γ, effect of the default through any other channel (pp)", 6, null, W);
    yAxis(g, y, W, "β(γ)");
    const body = g.append("g").attr("clip-path", clip);
    body.append("rect").attr("x", x(gs)).attr("width", W - x(gs)).attr("y", 0).attr("height", h).attr("fill", C.rose).attr("opacity", 0.12);
    body.append("path").datum(S).attr("fill", C.blue).attr("opacity", 0.3).attr("d", d3.area().x((d) => x(100 * d.gamma)).y0((d) => y(d.ar_low)).y1((d) => y(d.ar_high)));
    body.append("path").datum(S).attr("fill", "none").attr("stroke", C.blueD).attr("stroke-width", 2.2).attr("d", d3.line().x((d) => x(100 * d.gamma)).y((d) => y(d.beta)));
    body.append("line").attr("x1", 0).attr("x2", W).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", C.ink3);
    [[gs, "AR set includes 0"], [g0s, "β = 0"]].forEach(([gv, txt], k) => {
      body.append("line").attr("x1", x(gv)).attr("x2", x(gv)).attr("y1", 0).attr("y2", h).attr("stroke", C.roseD).attr("stroke-dasharray", "5 4");
      const label = `${txt}: γ = ${fmt(gv, 1)}`;
      const right = x(gv) + 6 + label.length * 7 < W;
      g.append("text").attr("class", "lbl").attr("x", right ? x(gv) + 6 : x(gv) - 6).attr("text-anchor", right ? "start" : "end")
        .attr("y", 12 + (narrow("chart-emp-excl") ? 16 * k : 0)).style("fill", C.roseD).text(label);
    });
    const beta = (rf - g0) / fs, lo = interp(g0, "ar_low"), hi = interp(g0, "ar_high");
    body.append("line").attr("x1", x(100 * g0)).attr("x2", x(100 * g0)).attr("y1", y(Math.min(hi, 2.6))).attr("y2", y(Math.max(lo, -1.2))).attr("stroke", C.ink).attr("stroke-width", 2.2);
    body.append("circle").attr("cx", x(100 * g0)).attr("cy", y(beta)).attr("r", 6.5).attr("fill", C.ink).attr("stroke", "#fff").attr("stroke-width", 2);
    document.getElementById("excl-cap").textContent = `At γ = ${fmt(100 * g0, 2)} pp, β = ${fmt(beta, 2)} with 95% Anderson-Rubin set [${fmt(lo, 2)}, ${fmt(hi, 2)}]. ` +
      `The set includes zero once γ reaches ${fmt(gs, 1)} pp, ${fmt(100 * ex.gamma_breakdown_significance_share_of_rf, 0)}% of the reduced-form spillover, and β reaches zero at ${fmt(g0s, 1)} pp.`;
  };
  slider.addEventListener("input", drawExcl);
  register(drawExcl);

  const T = E.toc;
  register(() => {
    const m = { l: 46, r: 14, t: 26, b: 52 };
    const { g, w: W, h, clip } = frame("chart-emp-toc", 280, m);
    const x = d3.scaleLinear().domain([0, 100]).range([0, W]);
    const y = d3.scaleLinear().domain([Math.min(-5, d3.min(T, (d) => 100 * d.lo)), Math.min(35, d3.max(T, (d) => 100 * d.hi))]).nice().range([h, 0]);
    xAxis(g, x, h, "Share of households prioritized (%)", 5, null, W);
    yAxis(g, y, W, "Gain over average effect (pp)");
    const body = g.append("g").attr("clip-path", clip);
    body.append("path").datum(T).attr("fill", C.blue).attr("opacity", 0.28).attr("d", d3.area().x((d) => x(100 * d.q)).y0((d) => y(100 * d.lo)).y1((d) => y(100 * d.hi)));
    body.append("line").attr("x1", 0).attr("x2", W).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", C.ink3);
    body.append("path").datum(T).attr("fill", "none").attr("stroke", C.blueD).attr("stroke-width", 2.2).attr("d", d3.line().x((d) => x(100 * d.q)).y((d) => y(100 * d.toc)));
    hover(g.selectAll(".pt").data(T).join("circle").attr("cx", (d) => x(100 * d.q)).attr("cy", (d) => y(100 * d.toc)).attr("r", 8).attr("fill", "transparent"),
      (d) => `Top ${fmt(100 * d.q, 0)}%: ${fmt(100 * d.toc, 1)} pp above average<br>95% band [${fmt(100 * d.lo, 1)}, ${fmt(100 * d.hi, 1)}]`);
  });
  document.getElementById("toc-cap").textContent = `Targeting operator characteristic with 95% bootstrap band. AUTOC = ${fmt(100 * tg.autoc, 1)} pp [${fmt(100 * tg.autoc_ci[0], 1)}, ${fmt(100 * tg.autoc_ci[1], 1)}].`;
  const P = E.permutations.map((d) => 100 * d.autoc), obs = 100 * tg.frt.statistic;
  register(() => {
    const m = { l: 40, r: 14, t: 26, b: 52 };
    const { g, w: W, h } = frame("chart-emp-perm", 280, m);
    const x = d3.scaleLinear().domain([Math.min(d3.min(P), obs) - 1, Math.max(d3.max(P), obs) + 1]).nice().range([0, W]);
    const bins = d3.bin().domain(x.domain()).thresholds(x.ticks(16))(P);
    const y = d3.scaleLinear().domain([0, d3.max(bins, (b) => b.length)]).nice().range([h, 0]);
    xAxis(g, x, h, "AUTOC with re-randomized sessions (pp)", 5, null, W);
    yAxis(g, y, W, "Permutations", 4);
    g.selectAll("rect.bin").data(bins).join("rect").attr("x", (b) => x(b.x0) + 1).attr("width", (b) => Math.max(0, x(b.x1) - x(b.x0) - 2))
      .attr("y", (b) => y(b.length)).attr("height", (b) => h - y(b.length)).attr("fill", C.gray).attr("opacity", 0.65);
    g.append("line").attr("x1", x(obs)).attr("x2", x(obs)).attr("y1", 0).attr("y2", h).attr("stroke", C.blueD).attr("stroke-width", 2.4);
    const right = x(obs) + 80 < W;
    g.append("text").attr("class", "lbl-b").attr("x", right ? x(obs) + 6 : x(obs) - 6).attr("text-anchor", right ? "start" : "end").attr("y", 12).text(`observed, p = ${fmt(tg.frt.p, 2)}`);
  });
  document.getElementById("perm-cap").textContent = `AUTOC in ${tg.frt.permutations} re-randomizations of the intensive session within natural villages.`;
}

// ------------------------------------------------------------------ RQ2 E0
function e0(E) {
  const est = [["diff_in_means", "Difference in means", "rose"], ["ols_adjusted", "Additive OLS adjustment", "yellow"],
    ["ipw_hajek", "IPW (Hájek)", "sage"], ["aipw_crossfit", "Cross-fitted AIPW", "blue"]];
  const SHORT = { diff_in_means: "DiM", ols_adjusted: "OLS", ipw_hajek: "IPW", aipw_crossfit: "AIPW" };
  let cond = "rct";
  const draw = () => {
    const rows = est.map(([k, lab, hue]) => {
      const r = E.summary.find((d) => d.condition === cond && d.estimator === k);
      return { label: lab, est: 100 * r.bias, lo: 100 * (r.bias - 1.96 * r.mc_se_bias), hi: 100 * (r.bias + 1.96 * r.mc_se_bias),
               band: [100 * (r.bias - r.sd), 100 * (r.bias + r.sd)], hue,
               valueText: `${pp(r.bias)} · ${fmt(100 * r.coverage, 0)}% cov.`, cov: r.coverage, mcc: r.mc_se_coverage, rmse: r.rmse };
    });
    intervalChart("chart-e0", rows, { domain: [-8, 17], title: "Bias (pp)", labelWidth: 150, rowH: 50,
      tipFn: (d) => `<b>${d.label}</b><br>bias ${pp(d.est / 100)} (95% MC [${fmt(d.lo, 2)}, ${fmt(d.hi, 2)}])<br>RMSE ${fmt(100 * d.rmse, 1)} pp<br>95% CI coverage ${fmt(100 * d.cov, 1)}% (MC SE ${fmt(100 * d.mcc, 1)})` });
    const caps = { rct: "Every estimator is centered on the truth, with coverage close to 95%.",
      observed: "IPW and AIPW remove the bias; additive OLS leaves some.",
      limited: "IPW stays centered but becomes noisy; AIPW has lower variance.",
      unobserved: "No estimator recovers the truth when attitude drives both vouchers and adoption." };
    document.getElementById("e0-cap").textContent = `${caps[cond]} Light bars: ±1 SD.`;
  };
  document.querySelectorAll("#e0-controls .seg").forEach((b) => b.addEventListener("click", () => {
    cond = b.dataset.cond;
    document.querySelectorAll("#e0-controls .seg").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    draw();
  }));
  register(draw);
  register(() => {
    const compact = narrow("chart-e0-sens");
    const m = { l: 44, r: compact ? 52 : 150, t: 26, b: 52 };
    const { g, w, h, clip } = frame("chart-e0-sens", 290, m);
    const x = d3.scaleLinear().domain([0, 1.5]).range([0, w]);
    const y = d3.scaleLinear().domain([-1, 16]).range([h, 0]);
    xAxis(g, x, h, "Strength of hidden confounding, g_A", 4, null, w);
    yAxis(g, y, w, "Bias (pp)", 4);
    const ends = [];
    const body = g.append("g").attr("clip-path", clip);
    for (const [k, lab, hue] of est) {
      const d = E.sensitivity.filter((r) => r.estimator === k);
      body.append("path").datum(d).attr("fill", HUE[hue][0]).attr("opacity", 0.3)
        .attr("d", d3.area().x((r) => x(r.g_a)).y0((r) => y(100 * (r.bias - 1.96 * r.mc_se_bias))).y1((r) => y(100 * (r.bias + 1.96 * r.mc_se_bias))));
      body.append("path").datum(d).attr("fill", "none").attr("stroke", HUE[hue][1]).attr("stroke-width", 2.2).attr("d", d3.line().x((r) => x(r.g_a)).y((r) => y(100 * r.bias)));
      hover(g.selectAll(null).data(d).join("circle").attr("cx", (r) => x(r.g_a)).attr("cy", (r) => y(100 * r.bias)).attr("r", 4.5).attr("fill", HUE[hue][1]).attr("stroke", "#fff"),
        (r) => `<b>${lab}</b><br>g_A = ${r.g_a}: bias ${pp(r.bias)}, coverage ${fmt(100 * r.coverage, 0)}%`);
      ends.push([y(100 * d[d.length - 1].bias), compact ? SHORT[k] : lab]);
    }
    endLabels(g, ends, w + 8, 14, h);
  });
}

// ------------------------------------------------------------------ RQ3 S1
function s1(S) {
  let topo = "spatial", delta = 0.6, est = "diff_in_means";
  const ESTS = { diff_in_means: ["Difference in means", "rose"], exposure_regression: ["Linear exposure regression", "yellow"],
    hajek_overall: ["Hájek 1-hop exposure", "sage"], saturation_contrast: ["Randomized saturation", "blue"] };
  segmented("s1-topo", Object.entries(TOPO), topo, (v) => { topo = v; draw(); }, "Network");
  segmented("s1-delta", [[0, "none"], [0.6, "moderate"], [1.2, "strong"]], delta, (v) => { delta = v; draw(); }, "Contagion δ");
  segmented("s1-est", Object.entries(ESTS).map(([k, v]) => [k, v[0]]), est, (v) => { est = v; draw(); }, "Estimator");
  const draw = () => {
    const tr = S.truth.filter((d) => d.topology === topo && d.delta === delta).sort((a, b) => a.theta - b.theta);
    const key = est === "diff_in_means" ? "diff_in_means" : est;
    const ee = S.summary.filter((d) => d.topology === topo && d.delta === delta && d.estimator === key).sort((a, b) => a.theta - b.theta);
    const m = { l: 50, r: 14, t: 26, b: 52 };
    const { g, w, h, clip } = frame("chart-s1", 340, m);
    const x = d3.scaleBand().domain([0, 1.5, 3]).range([0, w]).paddingInner(0.35).paddingOuter(0.2);
    const ymax = d3.max([...tr.map((d) => d.per_voucher), ...ee.map((d) => d.mean_est + 1.96 * d.sd)]);
    const y = d3.scaleLinear().domain([0, Math.max(0.3, ymax * 1.12)]).nice().range([h, 0]);
    xAxis(g, x, h, "Information spillover θ", 3, (d) => `θ = ${d}`, w);
    yAxis(g, y, w, "Incremental adoptions per voucher", 5, d3.format(".2f"));
    const bw = x.bandwidth() * 0.6;
    const col = g.selectAll(".c").data(tr).join("g").attr("transform", (d) => `translate(${x(d.theta)},0)`);
    col.append("rect").attr("x", 0).attr("width", bw).attr("y", (d) => y(d.EATE)).attr("height", (d) => h - y(d.EATE)).attr("fill", C.blue).attr("fill-opacity", 0.75).attr("stroke", C.blueD);
    col.append("rect").attr("x", 0).attr("width", bw).attr("y", (d) => y(d.per_voucher)).attr("height", (d) => Math.max(0, y(d.EATE) - y(d.per_voucher) - 1))
      .attr("fill", C.yellow).attr("fill-opacity", 0.75).attr("stroke", C.yellowD);
    col.append("text").attr("class", "lbl-b").attr("x", bw / 2).attr("text-anchor", "middle").attr("y", (d) => y(d.per_voucher) - 6).text((d) => `×${fmt(d.multiplier, 1)}`);
    hover(col.append("rect").attr("width", bw).attr("y", 0).attr("height", h).attr("fill", "transparent"),
      (d) => `<b>θ = ${d.theta}, δ = ${delta}</b><br>adoptions per voucher ${fmt(d.per_voucher, 3)}<br>direct effect ${fmt(d.EATE, 3)}<br>spillover on others ${fmt(d.per_voucher - d.EATE, 3)}<br>multiplier ${fmt(d.multiplier, 2)}×`);
    const [elab, ehue] = ESTS[est];
    const em = g.append("g").attr("clip-path", clip).selectAll(".e").data(ee).join("g").attr("transform", (d) => `translate(${x(d.theta) + bw + Math.min(18, x.bandwidth() * 0.2)},0)`);
    em.append("line").attr("y1", (d) => y(d.mean_est - 1.96 * d.sd)).attr("y2", (d) => y(d.mean_est + 1.96 * d.sd)).attr("stroke", HUE[ehue][1]).attr("stroke-width", 2.6).attr("stroke-linecap", "round");
    em.append("path").attr("d", d3.symbol(d3.symbolDiamond, 90)).attr("transform", (d) => `translate(0,${y(d.mean_est)})`).attr("fill", "#fff").attr("stroke", HUE[ehue][1]).attr("stroke-width", 2.2);
    hover(em.append("rect").attr("x", -12).attr("width", 24).attr("y", 0).attr("height", h).attr("fill", "transparent"), (d) => {
      const t = tr.find((r) => r.theta === d.theta);
      return `<b>${elab}</b>, θ = ${d.theta}, δ = ${delta}<br>mean estimate ${fmt(d.mean_est, 3)} (SD ${fmt(d.sd, 3)})<br>targets ${d.target === "EATE" ? "the direct effect" : "adoptions per voucher"}: ${fmt(d.truth, 3)}<br>adoptions per voucher ${fmt(t.per_voucher, 3)}` + (d.coverage != null ? `<br>CI coverage ${fmt(100 * d.coverage, 0)}%` : "");
    });
    document.getElementById("s1-legend").innerHTML =
      `<span><i style="background:${C.blue};opacity:.75"></i>Direct effect (EATE)</span><span><i style="background:${C.yellow};opacity:.8"></i>Spillover on other households</span>` +
      `<span><i class="sw-diamond" style="border-color:${HUE[ehue][1]}"></i>${elab}</span>`;
    const pv = S.summary.filter((d) => d.topology === topo && d.delta === delta && d.estimator === (est === "diff_in_means" ? "diff_in_means_as_per_voucher" : est)).sort((a, b) => a.theta - b.theta);
    const last = pv[pv.length - 1];
    document.getElementById("s1-cap").textContent = `Labels: spillover multiplier. ` +
      (est === "diff_in_means"
        ? `Read as adoptions per voucher, difference in means is off by ${fmt(100 * last.rel_bias, 0)}% at θ = 3.`
        : `At θ = 3 the relative bias is ${fmt(100 * last.rel_bias, 0)}%` + (last.coverage != null ? `, with 95% CI coverage of ${fmt(100 * last.coverage, 0)}%.` : "."));
    table("s1-table", [["θ", (r) => r.theta], ["Per voucher", (r) => fmt(r.t.per_voucher, 3)], ["Direct (EATE)", (r) => fmt(r.t.EATE, 3)],
      ["Mean estimate", (r) => fmt(r.mean_est, 3)], ["Rel. bias vs per voucher", (r) => `${fmt(100 * r.rel_bias, 0)}% ± ${fmt(196 * r.mc_se_rel_bias, 0)}`],
      ["SD", (r) => fmt(r.sd, 3)], ["CI coverage", (r) => (r.coverage == null ? "-" : `${fmt(100 * r.coverage, 0)}%`)]], pv.map((r) => ({ ...r, t: tr.find((q) => q.theta === r.theta) })));
  };
  register(draw);
  register(() => {
    const compact = narrow("chart-s1-res");
    const m = { l: 48, r: 14, t: 26, b: 52 };
    const { g, w, h } = frame("chart-s1-res", 300, m);
    const R = S.resolution;
    const x = d3.scaleLinear().domain([20, 50]).range([0, w]);
    const y = d3.scaleLinear().domain([-60, 5]).range([h, 0]);
    xAxis(g, x, h, "Ties crossing cluster boundaries (%)", 6, null, w);
    yAxis(g, y, w, "Relative bias (%)");
    g.append("line").attr("x1", 0).attr("x2", w).attr("y1", y(0)).attr("y2", y(0)).attr("stroke", C.ink3);
    const regimes = [[1.5, 0.6, "sage", -1], [3.0, 1.2, "blue", 1]];
    for (const [th, de, hue, side] of regimes) {
      const d = R.filter((r) => r.theta === th && r.delta === de).sort((a, b) => a.cross_cluster_edge_share - b.cross_cluster_edge_share);
      const col = HUE[hue][1];
      g.append("path").datum(d).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2.2).attr("d", d3.line().x((r) => x(100 * r.cross_cluster_edge_share)).y((r) => y(100 * r.rel_bias)));
      g.selectAll(null).data(d).join("line").attr("x1", (r) => x(100 * r.cross_cluster_edge_share)).attr("x2", (r) => x(100 * r.cross_cluster_edge_share))
        .attr("y1", (r) => y(100 * (r.rel_bias - 1.96 * r.mc_se_rel_bias))).attr("y2", (r) => y(100 * (r.rel_bias + 1.96 * r.mc_se_rel_bias))).attr("stroke", col).attr("stroke-width", 1.4);
      hover(g.selectAll(null).data(d).join("circle").attr("cx", (r) => x(100 * r.cross_cluster_edge_share)).attr("cy", (r) => y(100 * r.rel_bias)).attr("r", 6).attr("fill", col).attr("stroke", "#fff").attr("stroke-width", 2),
        (r) => `<b>θ = ${th}, δ = ${de}</b><br>${r.n_clusters} clusters, ${fmt(100 * r.cross_cluster_edge_share, 0)}% ties crossing<br>relative bias ${fmt(100 * r.rel_bias, 0)}% (MC SE ${fmt(100 * r.mc_se_rel_bias, 1)})<br>CI coverage ${fmt(100 * r.coverage, 0)}%`);
      d.forEach((r) => {
        const px = x(100 * r.cross_cluster_edge_share), py = y(100 * r.rel_bias) + side * 22;
        const txt = compact ? `${r.n_clusters} · ${fmt(100 * r.coverage, 0)}%` : `${r.n_clusters} clusters · ${fmt(100 * r.coverage, 0)}% cov.`;
        const tw = txt.length * 6.6;
        const anchor = px + tw / 2 > w ? "end" : px - tw / 2 < 0 ? "start" : "middle";
        g.append("text").attr("class", "lbl-muted").attr("x", px).attr("y", py + 4).attr("text-anchor", anchor)
          .attr("paint-order", "stroke").attr("stroke", "#fff").attr("stroke-width", 4).attr("stroke-linejoin", "round").text(txt);
      });
      const first = d[0];
      g.append("text").attr("class", "lbl-b").attr("x", x(100 * first.cross_cluster_edge_share)).attr("y", y(100 * first.rel_bias) + side * 40 + 4)
        .style("fill", col).text(`θ = ${th}, δ = ${de}`);
    }
  });
}

// ------------------------------------------------------------------ RQ4 S2
function s2(S) {
  const WORLDS = [["null_clean", "No spillover, no homophily"], ["null_confounded", "No spillover, homophily + shocks"],
    ["information", "Information spillover only"], ["contagion", "Contagion only"]];
  const EST = [["naive_peer", "Peer regression on contacts' adoption"], ["naive_peer_fe", "… with block fixed effects"],
    ["lagged_peer", "… on contacts' earlier adoption"], ["exposure_rf", "Regression on contacts' randomized vouchers"],
    ["iv_peer", "IV: contacts' adoption instrumented by their vouchers"]];
  let world = "null_confounded";
  segmented("s2-controls", WORLDS, world, (v) => { world = v; draw(); }, "True world");
  const caps = {
    null_clean: "No spillover and no shared drivers. Block fixed effects create a mechanical negative bias.",
    null_confounded: "Similar households cluster and share local shocks. The peer regression finds influence where there is none.",
    information: "Only contacts' vouchers matter. The IV credits the effect to contacts' adoption.",
    contagion: "Contacts' adoption raises adoption. The voucher-based analyses have low power for this two-step effect.",
  };
  const draw = () => {
    const compact = narrow("chart-s2");
    const m = { l: Math.min(250, Math.round(nodeOf("chart-s2").clientWidth * 0.42)), r: compact ? 12 : 46, t: 8, b: 52 };
    const { g, w, h } = frame("chart-s2", EST.length * (compact ? 64 : 50) + 60, m);
    const x = d3.scaleLinear().domain([0, 100]).range([0, w]);
    const y = d3.scaleBand().domain(EST.map((e) => e[0])).range([0, h]).padding(0.32);
    xAxis(g, x, h, "Rejects at 5% (% of 300 neighborhoods)", 5, null, w);
    g.append("line").attr("x1", x(5)).attr("x2", x(5)).attr("y1", 0).attr("y2", h).attr("stroke", C.ink).attr("stroke-dasharray", "2 3");
    const rows = EST.map(([k, lab]) => ({ k, lab, ...S.find((d) => d.world === world && d.estimator === k) }));
    const row = g.selectAll(".r").data(rows).join("g").attr("transform", (d) => `translate(0,${y(d.k)})`);
    const hue = (d) => (d.effect_exists ? "blue" : "rose");
    row.append("rect").attr("width", (d) => x(100 * d.rejection_rate)).attr("height", y.bandwidth()).attr("rx", 2)
      .attr("fill", (d) => HUE[hue(d)][0]).attr("fill-opacity", 0.8).attr("stroke", (d) => HUE[hue(d)][1]);
    row.append("line").attr("x1", (d) => x(Math.max(0, 100 * (d.rejection_rate - 1.96 * d.mc_se_rejection)))).attr("x2", (d) => x(Math.min(100, 100 * (d.rejection_rate + 1.96 * d.mc_se_rejection))))
      .attr("y1", y.bandwidth() / 2).attr("y2", y.bandwidth() / 2).attr("stroke", C.ink).attr("stroke-width", 1.3);
    row.append("text").attr("class", "lbl").attr("y", y.bandwidth() / 2 + 4)
      .attr("x", (d) => (x(100 * d.rejection_rate) + 40 > w + m.r ? x(100 * d.rejection_rate) - 6 : x(100 * (d.rejection_rate + 1.96 * d.mc_se_rejection)) + 6))
      .attr("text-anchor", (d) => (x(100 * d.rejection_rate) + 40 > w + m.r ? "end" : "start")).text((d) => `${pctLabel(100 * d.rejection_rate)}%`);
    row.each(function (d) { rowLabel(d3.select(this), d.lab, m.l - 14, y.bandwidth() / 2); });
    hover(row.append("rect").attr("x", -m.l).attr("width", w + m.l).attr("height", y.bandwidth()).attr("fill", "transparent"),
      (d) => `<b>${d.lab}</b><br>rejects in ${fmt(100 * d.rejection_rate, 1)}% of 300 neighborhoods (MC SE ${fmt(100 * d.mc_se_rejection, 1)})<br>mean estimate ${fmt(d.mean_est, 3)}<br>${d.effect_exists ? "true effect" : "false positive"}`);
    document.getElementById("s2-cap").textContent = caps[world] + " Dotted line: nominal 5%.";
  };
  register(draw);
}

// ------------------------------------------------------------------ RQ5 S3
function s3(S, D, MISS) {
  const SCEN = [["moderate|spatial", "Moderate, spatial"], ["moderate|small_world", "Moderate, small world"], ["moderate|scale_free", "Moderate, scale-free"],
    ["strong|spatial", "Strong, spatial"], ["none|spatial", "No spillovers, spatial"]];
  let scen = "moderate|spatial", budget = 0.1;
  segmented("s3-scen", SCEN, scen, (v) => { scen = v; draw(); drawEq(); }, "Spillovers");
  segmented("s3-budget", [[0.05, "5%"], [0.1, "10%"], [0.2, "20%"]], budget, (v) => { budget = v; draw(); drawEq(); }, "Budget");
  const naiveBox = document.getElementById("s3-naive");
  naiveBox.addEventListener("change", () => draw());
  const order = ["oracle", "network", "direct_param", "cate", "needs", "response", "degree", "random"];
  const sel = () => { const [sc, tp] = scen.split("|"); return S.filter((d) => d.scenario === sc && d.topology === tp && d.budget === budget); };
  const draw = () => {
    const compact = narrow("chart-s3");
    const rows = order.map((p) => ({ p, ...sel().find((d) => d.policy === p) }));
    const m = { l: Math.min(200, Math.round(nodeOf("chart-s3").clientWidth * 0.36)), r: compact ? 14 : 70, t: 8, b: 52 };
    const { g, w, h, clip } = frame("chart-s3", rows.length * 40 + 60, m);
    const xmax = d3.max(rows, (d) => Math.max(d.incremental + 1.96 * d.incremental_se, naiveBox.checked ? d.naive_predicted : 0));
    const xmin = d3.min(rows, (d) => Math.min(d.incremental - 1.96 * d.incremental_se, naiveBox.checked ? d.naive_predicted : Infinity));
    const x = d3.scaleLinear().domain([Math.max(0, xmin * 0.85), xmax * 1.04]).nice().range([0, w]);
    const y = d3.scaleBand().domain(order).range([0, h]).padding(0.3);
    xAxis(g, x, h, "Expected incremental adoptions per 2,000 households (95% CI)", 5, null, w);
    const rnd = rows.find((r) => r.p === "random");
    g.append("line").attr("x1", x(rnd.incremental)).attr("x2", x(rnd.incremental)).attr("y1", 0).attr("y2", h).attr("stroke", C.gray).attr("stroke-dasharray", "2 3");
    const row = g.selectAll(".r").data(rows).join("g").attr("transform", (d) => `translate(0,${y(d.p) + y.bandwidth() / 2})`);
    row.each(function (d) {
      const s = d3.select(this);
      rowLabel(s, compact ? POLICY[d.p][1] : POLICY[d.p][0], m.l - 14);
      const hue = POLICY[d.p][2];
      const body = s.append("g").attr("clip-path", clip);
      const it = { est: d.incremental, lo: d.incremental - 1.96 * d.incremental_se, hi: d.incremental + 1.96 * d.incremental_se, valueText: compact ? "" : fmt(d.incremental, 1) };
      drawInterval(body, it, x, HUE[hue][1], 3);
      const hollow = ["oracle", "random", "needs", "response"].includes(d.p);
      body.append("circle").attr("cx", x(d.incremental)).attr("r", 6.5).attr("fill", hollow ? "#fff" : HUE[hue][1]).attr("stroke", HUE[hue][1]).attr("stroke-width", 2.2);
      if (naiveBox.checked) body.append("path").attr("d", d3.symbol(d3.symbolDiamond, 70)).attr("transform", `translate(${x(d.naive_predicted)},0)`).attr("fill", C.rose).attr("stroke", C.roseD).attr("stroke-width", 1.4);
      placeValue(s, it, x, w, m.r);
    });
    hover(row.append("rect").attr("x", -m.l).attr("y", -y.bandwidth() / 2).attr("width", w + m.l).attr("height", y.bandwidth()).attr("fill", "transparent"),
      (d) => `<b>${POLICY[d.p][0]}</b><br>${fmt(d.incremental, 1)} incremental adoptions (± ${fmt(1.96 * d.incremental_se, 1)})<br>€${d3.format(",.0f")(d.eur_per_adoption)} per incremental adoption<br>${fmt(100 * d.spill_share, 0)}% among households without a voucher<br>${fmt(100 * d.low_share, 0)}% among low-income households<br>no-interference evaluation: ${fmt(d.naive_predicted, 1)}`);
    document.getElementById("s3-cap").textContent = "Dotted line: random allocation." +
      (naiveBox.checked ? ` Rose diamonds: no-interference evaluation, which ranks CATE targeting first in ${fmt(100 * K.s3.naive_picks_cate_share, 1)}% of replications.` : "");
    table("s3-table", [["Policy", (r) => POLICY[r.p][0]], ["Incremental adoptions", (r) => fmt(r.incremental, 1)], ["95% CI ±", (r) => fmt(1.96 * r.incremental_se, 1)],
      ["€ per adoption", (r) => d3.format(",.0f")(r.eur_per_adoption)], ["Via spillover", (r) => `${fmt(100 * r.spill_share, 0)}%`],
      ["Low-income share", (r) => `${fmt(100 * r.low_share, 0)}%`], ["No-interference evaluation", (r) => fmt(r.naive_predicted, 1)]], rows);
  };
  // decomposition of the network-aware gain
  register(() => {
    const compact = narrow("chart-s3-dec");
    const cases = [["none", "spatial", "No spillovers, spatial"], ["moderate", "spatial", "Moderate, spatial"], ["moderate", "small_world", "Moderate, small world"],
      ["moderate", "scale_free", "Moderate, scale-free"], ["strong", "spatial", "Strong, spatial"]];
    const m = { l: compact ? 104 : 150, r: 14, t: 8, b: 52 };
    const { g, w, h, clip } = frame("chart-s3-dec", cases.length * 54 + 60, m);
    const get = (sc, tp, pol, ref) => D.find((d) => d.scenario === sc && d.topology === tp && d.policy === pol && d.reference === ref);
    const vals = cases.flatMap(([sc, tp]) => [get(sc, tp, "network", "direct_param"), get(sc, tp, "direct_param", "cate")]);
    const x = d3.scaleLinear().domain([Math.min(-5, d3.min(vals, (d) => d.ci_low)), d3.max(vals, (d) => d.ci_high) * 1.05]).nice().range([0, w]);
    const y = d3.scaleBand().domain(cases.map((c) => c[2])).range([0, h]).padding(0.25);
    xAxis(g, x, h, "Difference in incremental adoptions (paired)", 5, null, w);
    g.append("line").attr("x1", x(0)).attr("x2", x(0)).attr("y1", 0).attr("y2", h).attr("stroke", C.ink3);
    cases.forEach(([sc, tp, lab]) => {
      const r = g.append("g").attr("transform", `translate(0,${y(lab) + y.bandwidth() / 2})`);
      rowLabel(r, lab, m.l - 14);
      [[get(sc, tp, "network", "direct_param"), "blue", -8, "Network-aware - direct-effect model"], [get(sc, tp, "direct_param", "cate"), "sage", 8, "Direct-effect model - CATE"]].forEach(([d, hue, dy, name]) => {
        const it = r.append("g").attr("transform", `translate(0,${dy})`).attr("clip-path", clip);
        drawInterval(it, { lo: d.ci_low, hi: d.ci_high }, x, HUE[hue][1], 2.4);
        if (hue === "sage") it.append("rect").attr("x", x(d.diff) - 4.5).attr("y", -4.5).attr("width", 9).attr("height", 9).attr("rx", 1).attr("fill", HUE[hue][1]);
        else it.append("circle").attr("cx", x(d.diff)).attr("r", 5).attr("fill", HUE[hue][1]);
        hover(it.append("rect").attr("x", 0).attr("y", -7).attr("width", w).attr("height", 14).attr("fill", "transparent"),
          () => `<b>${lab}</b><br>${name}: ${fmt(d.diff, 1)}<br>95% CI [${fmt(d.ci_low, 1)}, ${fmt(d.ci_high, 1)}]`);
      });
    });
  });
  // missing ties
  register(() => {
    const compact = narrow("chart-s3-miss");
    const m = { l: 44, r: compact ? 66 : 150, t: 26, b: 52 };
    const { g, w, h, clip } = frame("chart-s3-miss", 290, m);
    const pols = ["network", "direct_param", "cate", "degree"];
    const data = pols.map((p) => [p, MISS.filter((d) => d.policy === p).sort((a, b) => a.missing_ties - b.missing_ties)]);
    const all = data.flatMap(([, d]) => d);
    const x = d3.scaleLinear().domain([0, 75]).range([0, w]);
    const y = d3.scaleLinear().domain([d3.min(all, (d) => d.incremental - 2 * d.se) * 0.97, d3.max(all, (d) => d.incremental + 2 * d.se) * 1.02]).nice().range([h, 0]);
    xAxis(g, x, h, "Ties missing from the planner's network (%)", 4, null, w);
    yAxis(g, y, w, "Incremental adoptions", 5);
    const body = g.append("g").attr("clip-path", clip);
    const ends = [];
    for (const [p, d] of data) {
      const [fill, stroke] = HUE[POLICY[p][2]];
      body.append("path").datum(d).attr("fill", fill).attr("opacity", 0.25).attr("d", d3.area().x((r) => x(100 * r.missing_ties)).y0((r) => y(r.incremental - 1.96 * r.se)).y1((r) => y(r.incremental + 1.96 * r.se)));
      body.append("path").datum(d).attr("fill", "none").attr("stroke", stroke).attr("stroke-width", 2.2).attr("d", d3.line().x((r) => x(100 * r.missing_ties)).y((r) => y(r.incremental)));
      hover(g.selectAll(null).data(d).join("circle").attr("cx", (r) => x(100 * r.missing_ties)).attr("cy", (r) => y(r.incremental)).attr("r", 4.5).attr("fill", stroke).attr("stroke", "#fff"),
        (r) => `<b>${POLICY[p][0]}</b><br>${fmt(100 * r.missing_ties, 0)}% of ties missing: ${fmt(r.incremental, 1)} (± ${fmt(1.96 * r.se, 1)})`);
      ends.push([y(d[d.length - 1].incremental), compact ? { network: "Network", direct_param: "Direct", cate: "CATE", degree: "Degree" }[p] : POLICY[p][0]]);
    }
    endLabels(g, ends, w + 8, 14, h);
  });
  const drawEq = () => {
    const compact = narrow("chart-s3-eq");
    const rows = sel();
    const m = { l: 48, r: 14, t: 30, b: 52 };
    const { g, w, h } = frame("chart-s3-eq", 340, m);
    const shown = rows.filter((r) => r.policy !== "oracle");
    const x = d3.scaleLinear().domain([Math.min(30, d3.min(shown, (r) => 100 * r.low_share) - 3), d3.max(shown, (r) => 100 * r.low_share) + (compact ? 4 : 14)]).nice().range([0, w]);
    const y = d3.scaleLinear().domain(d3.extent(shown, (r) => r.incremental)).nice().range([h, 0]);
    xAxis(g, x, h, "Low-income share of incremental adoptions (%)", 5, null, w);
    yAxis(g, y, w, "Incremental adoptions");
    g.append("line").attr("x1", x(100 / 3)).attr("x2", x(100 / 3)).attr("y1", 0).attr("y2", h).attr("stroke", C.ink3).attr("stroke-dasharray", "2 3");
    const path = ["network", "network_eq0.5", "network_eq1.0", "network_eq2.0"].map((p) => rows.find((r) => r.policy === p));
    g.append("path").datum(path).attr("fill", "none").attr("stroke", C.blueD).attr("stroke-width", 2.2).attr("d", d3.line().x((r) => x(100 * r.low_share)).y((r) => y(r.incremental)));
    hover(g.selectAll(".lam").data(path).join("circle").attr("cx", (r) => x(100 * r.low_share)).attr("cy", (r) => y(r.incremental)).attr("r", 5.5).attr("fill", C.blueD).attr("stroke", "#fff").attr("stroke-width", 1.5),
      (r) => `<b>Network-aware, λ = ${r.policy === "network" ? 0 : r.policy.replace("network_eq", "").replace(".0", "")}</b><br>${fmt(r.incremental, 1)} adoptions, ${fmt(100 * r.low_share, 0)}% low-income`);
    // on narrow screens only the two ends of the frontier are labeled
    const lamPts = compact ? [path[0], path[path.length - 1]] : path;
    const lamY = (r) => y(r.incremental) + 19;
    g.selectAll(".laml").data(lamPts).join("text").attr("class", "lbl-muted").attr("x", (r) => x(100 * r.low_share)).attr("text-anchor", "middle").attr("y", lamY)
      .text((r) => `λ = ${r.policy === "network" ? 0 : r.policy.replace("network_eq", "").replace(".0", "")}`);
    const pts = ["direct_param", "cate", "needs", "response", "degree", "random"].map((p) => rows.find((r) => r.policy === p));
    hover(g.selectAll(".p").data(pts).join("circle").attr("cx", (r) => x(100 * r.low_share)).attr("cy", (r) => y(r.incremental)).attr("r", 6.5)
      .attr("fill", (r) => HUE[POLICY[r.policy][2]][1]).attr("stroke", "#fff").attr("stroke-width", 2),
      (r) => `<b>${POLICY[r.policy][0]}</b><br>${fmt(r.incremental, 1)} adoptions, ${fmt(100 * r.low_share, 0)}% low-income`);
    const shortName = (pol) => (compact && pol === "direct_param" ? "Direct model" : POLICY[pol][1]);
    const lab = pts.map((r) => [y(r.incremental), x(100 * r.low_share), shortName(r.policy)]).sort((a, b) => a[0] - b[0]);
    const placed = lamPts.map((r) => [x(100 * r.low_share), lamY(r)]);
    for (const [yy, xx, t] of lab) {
      let yv = yy + 4;
      for (const [px, py] of placed) if (Math.abs(px - xx) < 110 && Math.abs(yv - py) < 13) yv = py + 13;
      placed.push([xx, yv]);
      const tw = t.length * 7, right = xx + 10 + tw < w;
      g.append("text").attr("class", "lbl").attr("x", right ? xx + 10 : xx - 10).attr("y", Math.min(yv, h - 2)).attr("text-anchor", right ? "start" : "end").text(t);
    }
  };
  register(draw);
  register(drawEq);
}

// ------------------------------------------------------------------ hero animation
function netGeometry(SB, svgSel, width, height, pad = 18) {
  const x = d3.scaleLinear().domain(d3.extent(SB.x)).range([pad, width - pad]);
  const y = d3.scaleLinear().domain(d3.extent(SB.y)).range([height - pad, pad]);
  svgSel.attr("viewBox", `0 0 ${width} ${height}`);
  const edges = [];
  SB.neighbors.forEach((nb, i) => nb.forEach((j) => { if (j > i) edges.push([i, j]); }));
  return { x, y, edges };
}
function drawEdges(svg, SB, x, y, edges) {
  svg.append("g").selectAll("line").data(edges).join("line").attr("x1", (e) => x(SB.x[e[0]])).attr("y1", (e) => y(SB.y[e[0]]))
    .attr("x2", (e) => x(SB.x[e[1]])).attr("y2", (e) => y(SB.y[e[1]]))
    .attr("stroke", (e) => (SB.block[e[0]] === SB.block[e[1]] ? C.grayL : "#e9ecef")).attr("stroke-width", (e) => (SB.block[e[0]] === SB.block[e[1]] ? 0.9 : 0.6));
}
function classify(sb, z, noise, r) {
  const a = sb.outcome(z, noise.E1[r], noise.E2[r]);
  const y = Uint8Array.from(a.y), y1 = Uint8Array.from(a.y1);
  const b = sb.outcome(new Float64Array(sb.n), noise.E1[r], noise.E2[r]);
  return Array.from({ length: sb.n }, (_, i) => (b.y[i] ? "baseline" : y1[i] ? (z[i] ? "direct" : "spill1") : y[i] ? "wave2" : "none"));
}
const NODE = { none: ["#ffffff", C.gray], baseline: [C.gray, C.grayD], direct: [C.blue, C.blueD], spill1: [C.yellow, C.yellowD], wave2: [C.yellow, C.yellowD] };

function hero(SB, noise) {
  const sb = new Sandbox(SB, 1.5, 0.6);
  const budget = 0.10 * sb.n * sb.costMean;
  const z = sb.fill(sb.order("network", budget), budget);
  const cls = classify(sb, z, noise, 0);
  const svg = d3.select("#hero-svg");
  const { x, y, edges } = netGeometry(SB, svg, 720, 576);
  svg.selectAll("*").remove();
  drawEdges(svg, SB, x, y, edges);
  const nodes = svg.append("g").selectAll("circle").data(d3.range(sb.n)).join("circle")
    .attr("cx", (i) => x(SB.x[i])).attr("cy", (i) => y(SB.y[i])).attr("r", 4.3).attr("stroke-width", 1.1);
  const rings = svg.append("g").selectAll("circle").data(d3.range(sb.n).filter((i) => z[i] === 1)).join("circle")
    .attr("cx", (i) => x(SB.x[i])).attr("cy", (i) => y(SB.y[i])).attr("r", 8.5).attr("fill", "none").attr("stroke", C.blueD).attr("stroke-width", 2);
  const count = (k) => cls.filter((c) => c === k).length;
  const nV = z.reduce((s, v) => s + v, 0), n1 = count("direct") + count("spill1"), n2 = count("wave2");
  const cap = document.getElementById("hero-cap");
  const paint = (sel, k) => sel.attr("fill", NODE[k][0]).attr("stroke", NODE[k][1]);
  const steps = [
    [0, () => { nodes.each(function (i) { paint(d3.select(this), cls[i] === "baseline" ? "baseline" : "none"); }); rings.attr("opacity", 0);
      cap.textContent = `A 300-household neighborhood. ${count("baseline")} gray households would retrofit anyway.`; }],
    [1100, () => { rings.transition().duration(500).attr("opacity", 1);
      cap.textContent = `Vouchers go to ${nV} households: the network-aware allocation for a 10% budget.`; }],
    [2400, () => { nodes.filter((i) => cls[i] === "direct" || cls[i] === "spill1").transition().duration(500).attr("fill", (i) => NODE[cls[i]][0]).attr("stroke", (i) => NODE[cls[i]][1]).attr("r", 5.6);
      cap.textContent = `Year 1: ${n1} more adopt, ${count("direct")} with a voucher (blue) and ${count("spill1")} through advice from contacts (yellow).`; }],
    [3900, () => { nodes.filter((i) => cls[i] === "wave2").transition().duration(600).attr("fill", NODE.wave2[0]).attr("stroke", NODE.wave2[1]).attr("r", 5.6);
      cap.textContent = `Year 2: ${n2} more adopt after seeing contacts retrofit. The program caused ${n1 + n2} adoptions.`; }],
  ];
  let timers = [];
  const play = () => {
    timers.forEach(clearTimeout);
    nodes.attr("r", 4.3);
    if (reduceMotion) { steps.forEach(([, f]) => f()); return; }
    timers = steps.map(([t, f]) => setTimeout(f, t));
  };
  document.getElementById("hero-replay").onclick = play;
  play();
}

// ------------------------------------------------------------------ sandbox
function sandbox(SB, noise) {
  const els = { theta: "sb-theta", delta: "sb-delta", budget: "sb-budget", strategy: "sb-strategy" };
  const get = (k) => document.getElementById(els[k]);
  const LABEL = { network: "Network-aware greedy", cate: "Largest effect per €", response: "Likeliest adopters per €",
    needs: "Greatest need", degree: "Most contacts", random: "Random" };
  const HUEOF = { network: "blue", cate: "yellow", response: "gray", needs: "gray", degree: "rose", random: "gray" };
  const svg = d3.select("#sb-svg");
  const { x, y, edges } = netGeometry(SB, svg, 720, 600);
  drawEdges(svg, SB, x, y, edges);
  const nodeG = svg.append("g");
  const ringG = svg.append("g");
  document.getElementById("sb-legend").innerHTML = [["Does not adopt", "#fff", C.gray], ["Would adopt anyway", C.gray, C.grayD], ["Voucher, adopts", C.blue, C.blueD],
    ["No voucher, adopts via neighbors", C.yellow, C.yellowD]].map(([t, f, s]) => `<span><i style="background:${f};border:1.5px solid ${s}"></i>${t}</span>`).join("") +
    `<span><i style="border:2px solid ${C.blueD};background:#fff"></i>Voucher</span>`;
  let cache = { key: null, results: null };
  const update = () => {
    const theta = +get("theta").value, delta = +get("delta").value, bshare = +get("budget").value / 100, strat = get("strategy").value;
    document.getElementById("sb-theta-out").textContent = theta.toFixed(2);
    document.getElementById("sb-delta-out").textContent = delta.toFixed(1);
    document.getElementById("sb-budget-out").textContent = `${(bshare * 100).toFixed(0)}%`;
    const sb = new Sandbox(SB, theta, delta);
    const budget = bshare * sb.n * sb.costMean;
    const key = `${theta}|${delta}|${bshare}`;
    if (cache.key !== key) {
      const results = {};
      for (const s of STRATEGIES) { const z = sb.fill(sb.order(s, budget), budget); results[s] = { z, ...sb.evaluate(z, noise) }; }
      cache = { key, results };
    }
    const res = cache.results[strat];
    const cls = classify(sb, res.z, noise, 0);
    nodeG.selectAll("circle").data(d3.range(sb.n)).join("circle").attr("cx", (i) => x(SB.x[i])).attr("cy", (i) => y(SB.y[i]))
      .attr("r", (i) => (cls[i] === "none" ? 4.2 : 5.6)).attr("fill", (i) => NODE[cls[i]][0]).attr("stroke", (i) => NODE[cls[i]][1]).attr("stroke-width", 1.1)
      .call(hover, (i) => `Household ${i + 1}<br>${SB.apartment[i] ? "Apartment" : "Single-family"}, ${SB.low_income[i] ? "low income" : "not low income"}<br>${sb.deg[i]} contacts, voucher cost €${d3.format(",")(SB.cost[i])}<br>${res.z[i] ? "Voucher" : "No voucher"}; ${{ none: "does not adopt", baseline: "would adopt anyway", direct: "adopts because of the voucher", spill1: "adopts through contacts' advice", wave2: "adopts after contacts retrofit" }[cls[i]]}`);
    ringG.selectAll("circle").data(d3.range(sb.n).filter((i) => res.z[i] === 1)).join("circle").attr("cx", (i) => x(SB.x[i])).attr("cy", (i) => y(SB.y[i]))
      .attr("r", 8.5).attr("fill", "none").attr("stroke", C.blueD).attr("stroke-width", 2).attr("pointer-events", "none");
    document.getElementById("sb-readout").innerHTML = `<strong>${fmt(res.incremental, 1)}</strong>expected incremental adoptions from ${res.n_treated} vouchers (€${d3.format(",")(res.spent)}). ` +
      `${fmt(res.incremental_untreated, 1)} of them happen in households without a voucher; ${fmt(res.incremental_low, 1)} among low-income households.`;
    const rows = STRATEGIES.map((s) => ({ s, ...cache.results[s] })).sort((a, b) => b.incremental - a.incremental);
    const compact = narrow("chart-sb");
    const m = { l: Math.min(180, Math.round(nodeOf("chart-sb").clientWidth * 0.4)), r: compact ? 36 : 50, t: 8, b: 52 };
    const { g, w, h } = frame("chart-sb", rows.length * 36 + 60, m);
    const xs = d3.scaleLinear().domain([0, d3.max(rows, (r) => r.incremental) * 1.1 || 1]).nice().range([0, w]);
    const ys = d3.scaleBand().domain(rows.map((r) => r.s)).range([0, h]).padding(0.28);
    xAxis(g, xs, h, "Expected incremental adoptions", 5, null, w);
    const row = g.selectAll(".r").data(rows).join("g").attr("transform", (r) => `translate(0,${ys(r.s)})`);
    const [hf, hs] = [(r) => HUE[HUEOF[r.s]][0], (r) => HUE[HUEOF[r.s]][1]];
    row.append("rect").attr("width", (r) => xs(r.incremental - r.incremental_untreated)).attr("height", ys.bandwidth()).attr("fill", hs).attr("rx", 2);
    row.append("rect").attr("x", (r) => xs(r.incremental - r.incremental_untreated) + 2).attr("width", (r) => Math.max(0, xs(r.incremental) - xs(r.incremental - r.incremental_untreated) - 2))
      .attr("height", ys.bandwidth()).attr("fill", hf).attr("opacity", 0.55).attr("rx", 2);
    row.append("text").attr("class", "lbl").attr("x", (r) => xs(r.incremental) + 6).attr("y", ys.bandwidth() / 2 + 4).text((r) => fmt(r.incremental, 1));
    row.each(function (r) { rowLabel(d3.select(this), LABEL[r.s], m.l - 14, ys.bandwidth() / 2); });
    row.selectAll("text.lbl").filter(function () { return this.getAttribute("text-anchor") === "end"; }).style("font-weight", (r) => (r.s === strat ? 700 : 400));
    hover(row.append("rect").attr("x", -m.l).attr("width", w + m.l).attr("height", ys.bandwidth()).attr("fill", "transparent"),
      (r) => `<b>${LABEL[r.s]}</b><br>${fmt(r.incremental, 1)} incremental adoptions<br>${fmt(r.incremental - r.incremental_untreated, 1)} by voucher households (solid), ${fmt(r.incremental_untreated, 1)} by others (light)<br>${r.n_treated} vouchers`);
  };
  let t;
  const schedule = () => { clearTimeout(t); t = setTimeout(update, 120); };
  ["theta", "delta", "budget"].forEach((k) => get(k).addEventListener("input", schedule));
  get("strategy").addEventListener("change", update);
  register(update);
}

// ------------------------------------------------------------------ table-of-contents highlight
function tocSpy() {
  const links = [...document.querySelectorAll(".toc a")];
  const map = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  const obs = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) { links.forEach((a) => a.classList.remove("active")); map.get(e.target.id)?.classList.add("active"); }
  }, { rootMargin: "-30% 0px -60% 0px" });
  document.querySelectorAll("main section[id]").forEach((s) => obs.observe(s));
}

main().catch((err) => {
  console.error(err);
  const msg = document.createElement("p");
  msg.className = "aside";
  msg.textContent = `The explorer could not load its data: ${err.message}`;
  document.getElementById("main").prepend(msg);
});
