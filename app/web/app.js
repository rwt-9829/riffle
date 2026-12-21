"use strict";
const $ = id => document.getElementById(id);
const RANKS = "AKQJT98765432", SUITS = "shdc";
const SUIT_SIGN = {s: "♠", h: "♥", d: "♦", c: "♣"};
const STREETS = ["flop", "turn", "river"];
const BETS = ["#f3c552", "#f09f3f", "#e86e3a", "#d5412f", "#ad2338", "#7c1537"];
const ACTION = {fold: "#4c7fb9", passive: "#3fa672", allin: "#8b2a6b"};
const PANELS = [["hand", "Hand"], ["breakdown", "Breakdown"], ["ranges", "Ranges"], ["graph", "Graph"], ["runouts", "Runouts"]];
let meta, setup, chain = [], current = -1, seat = null, mode = "strategy", panel = "hand";
let pinned = null, hovered = null, isolate = null, isolateLock = false, filters = new Set(), editing = 0, painting = null;
/* Lock editor: the strategy being drawn for the decision on screen, by combo, and the mix the brush paints. */
let draft = null, brush = null, brushing = false;

const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids.filter(k => k != null));
  return node;
};
const svg = (tag, attrs = {}, ...kids) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  node.append(...kids);
  return node;
};
const bb = chips => {
  const x = chips / 100;
  return x.toFixed(Math.abs(x) >= 100 ? 1 : 2).replace(/\.?0+$/, "");
};
const pct = x => (100 * x).toFixed(x > 0.0005 && x < 0.0995 ? 1 : 0) + "%";
const combosIn = hand => hand.length === 2 ? 6 : hand[2] === "s" ? 4 : 12;
const cardEl = (c, small) => el("span", {className: "card " + c[1] + (small ? " small" : ""), textContent: c[0] + SUIT_SIGN[c[1]]});
const cardsOf = text => text.match(/../g) || [];
const cardText = text => cardsOf(text).map(c => c[0] + SUIT_SIGN[c[1]]).join("");
const seatName = (q, names) => (q ? "IP " : "OOP ") + names[q];

async function api(path, body) {
  const res = await fetch(path, body ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {});
  const data = await res.json();
  if (res.status !== 200) throw new Error(data.error || "Request failed");
  return data;
}

function colors(actions) {
  const bets = actions.filter(a => a.kind === "bet" || a.kind === "raise");
  return actions.map(a => {
    if (a.kind === "fold") return ACTION.fold;
    if (a.kind === "check" || a.kind === "call") return ACTION.passive;
    if (a.kind === "allin") return ACTION.allin;
    const i = bets.indexOf(a);
    return BETS[bets.length === 1 ? 3 : Math.round(i * (BETS.length - 2) / (bets.length - 1))];
  });
}

/* A value in [0, 1] as ink density. Hue stays reserved for actions. */
function ink(t) {
  const css = getComputedStyle(document.documentElement);
  const lo = parseFloat(css.getPropertyValue("--heat-lo")), hi = parseFloat(css.getPropertyValue("--heat-hi"));
  return "hsl(210 6% " + (lo + (hi - lo) * Math.max(0, Math.min(1, t))) + "%)";
}

/* ---------- setup ---------- */
function save() { localStorage.setItem("solver-setup", JSON.stringify(setup)); }

function applyPreset(id) {
  const p = meta.presets.find(x => x.id === id);
  if (!p) return;
  Object.assign(setup, {preset: id, format: p.format, pot: p.pot / 100, stack: p.stack / 100,
                        ranges: [{...p.ranges[0]}, {...p.ranges[1]}], names: [p.oop_name, p.ip_name]});
}

const rangeCombos = range => Object.entries(range).reduce((s, [h, w]) => s + w * combosIn(h), 0);

function drawSpot() {
  const p = meta.presets.find(x => x.id === setup.preset);
  const sep = () => el("span", {className: "sep", textContent: "/"});
  const t = setup.tree;
  $("spot").replaceChildren(
    el("b", {textContent: setup.names[0] + " vs " + setup.names[1]}), sep(),
    (p ? p.label : "custom ranges"), sep(), "pot " + setup.pot + " bb", sep(), setup.stack + " bb behind", sep(),
    el("b", {textContent: setup.board.length ? cardText(setup.board.join("")) : "no board"}), sep(),
    "bets " + STREETS.map(s => t[s].bet_sizes.join(" ")).join(" | "), sep(), limitText());
  document.querySelector("main").classList.toggle("no-setup", !!setup.hidden);
}

function drawSetup() {
  const formats = [...new Set(meta.presets.map(p => p.format))];
  $("format").replaceChildren(...formats.map(f => el("option", {value: f, textContent: f, selected: f === setup.format})));
  $("preset").replaceChildren(...(setup.preset ? [] : [el("option", {value: "", textContent: "Custom ranges", selected: true})]),
    ...meta.presets.filter(p => p.format === setup.format).map(p => el("option", {value: p.id, textContent: p.label, selected: p.id === setup.preset})));
  $("pot").value = setup.pot;
  $("stack").value = setup.stack;
  $("board").replaceChildren(...setup.board.map(c => cardEl(c)));
  if (!setup.board.length) $("board").append(el("span", {className: "hint", textContent: "Pick cards below"}));
  $("deck").replaceChildren(...deckButtons(setup.board, c => {
    const i = setup.board.indexOf(c);
    if (i >= 0) setup.board.splice(i, 1);
    else if (setup.board.length < 5) setup.board.push(c);
    drawSetup();
  }));
  [0, 1].forEach(i => {
    const total = rangeCombos(setup.ranges[i]);
    $("range" + i).replaceChildren(el("b", {textContent: seatName(i, setup.names)}),
      el("span", {textContent: total.toFixed(1) + " combos  " + pct(total / 1326)}));
  });
  $("tree-preset").replaceChildren(el("option", {value: "", textContent: "Custom sizes"}),
    ...meta.trees.map(t => el("option", {value: t.id, textContent: t.label, selected: t.id === setup.treePreset})));
  $("tree").tBodies[0].replaceChildren(...STREETS.map(s => el("tr", {},
    el("td", {textContent: s[0].toUpperCase() + s.slice(1)}),
    ...["bet_sizes", "raise_sizes"].map(k => el("td", {}, el("input", {
      type: "text", value: setup.tree[s][k].join(" "), ariaLabel: s + " " + k,
      onchange: e => {
        setup.tree[s][k] = e.target.value.split(/[\s,]+/).map(Number).filter(x => x > 0);
        setup.treePreset = "";
        drawSetup();
      }}))))));
  const t = setup.tree.flop;
  $("allin").checked = t.allin;
  $("max-raises").value = t.max_raises >= 1000 ? "" : t.max_raises;
  $("threshold").value = t.allin_threshold_pct;
  $("allin-max").value = t.allin_max_pot_pct;
  const timed = setup.stop !== "iterations";
  $("stop").value = timed ? "seconds" : "iterations";
  $("amount").min = timed ? meta.min_seconds : 1;
  $("amount").max = timed ? meta.max_seconds : meta.max_iterations;
  $("amount").step = timed ? "any" : 1;
  $("amount").value = timed ? setup.seconds : setup.iterations;
  drawSpot();
  save();
  fit(document.querySelector("aside"));
}

function deckButtons(selected, onPick, blocked = []) {
  const out = [];
  for (const s of SUITS) for (const r of RANKS) {
    const c = r + s;
    out.push(el("button", {type: "button", className: s + (selected.includes(c) ? " on" : ""), textContent: r + SUIT_SIGN[s],
                           disabled: blocked.includes(c), onclick: () => onPick(c)}));
  }
  return out;
}

function everyStreet(key, value) {
  STREETS.forEach(s => { setup.tree[s][key] = value; });
  setup.treePreset = "";
  save();
}

function bindSetup() {
  $("format").onchange = e => {
    setup.format = e.target.value;
    applyPreset(meta.presets.find(p => p.format === setup.format).id);
    drawSetup();
  };
  $("preset").onchange = e => { applyPreset(e.target.value); drawSetup(); };
  $("pot").onchange = e => { setup.pot = +e.target.value; drawSetup(); };
  $("stack").onchange = e => { setup.stack = +e.target.value; drawSetup(); };
  $("random").onclick = () => {
    const deck = [...RANKS].flatMap(r => [...SUITS].map(s => r + s));
    setup.board = [];
    while (setup.board.length < 3) setup.board.push(...deck.splice(Math.floor(Math.random() * deck.length), 1));
    drawSetup();
  };
  $("clear-board").onclick = () => { setup.board = []; drawSetup(); };
  $("tree-preset").onchange = e => {
    const t = meta.trees.find(x => x.id === e.target.value);
    if (t) { setup.tree = JSON.parse(JSON.stringify(t.tree)); setup.treePreset = t.id; }
    drawSetup();
  };
  $("allin").onchange = e => everyStreet("allin", e.target.checked);
  $("max-raises").onchange = e => everyStreet("max_raises", e.target.value === "" ? 1000 : Math.max(0, Math.round(+e.target.value)));
  $("threshold").onchange = e => everyStreet("allin_threshold_pct", +e.target.value);
  $("allin-max").onchange = e => everyStreet("allin_max_pot_pct", +e.target.value);
  $("stop").onchange = e => { setup.stop = e.target.value; drawSetup(); };
  $("amount").onchange = e => {
    const timed = setup.stop !== "iterations", n = +e.target.value;
    if (timed) setup.seconds = Math.min(meta.max_seconds, Math.max(meta.min_seconds, Math.round(n * 10) / 10 || meta.default_seconds));
    else setup.iterations = Math.min(meta.max_iterations, Math.max(1, Math.round(n) || 500));
    drawSetup();
  };
  document.querySelectorAll("aside details").forEach(d => { d.ontoggle = () => fit(document.querySelector("aside")); });
  $("range0").onclick = () => openRange(0);
  $("range1").onclick = () => openRange(1);
  $("solve").onclick = solve;
  $("spot").onclick = toggleSetup;
  $("theme").onclick = toggleTheme;
  $("keys").onclick = () => $("keys-dialog").showModal();
  $("recent").onchange = e => { const id = e.target.value; e.target.value = ""; if (id) reopen(id); };
}

function toggleSetup() { setup.hidden = !setup.hidden; drawSpot(); save(); if (chain[current]) draw(); }

function toggleTheme() {
  const next = document.documentElement.dataset.theme === "ink" ? "paper" : "ink";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("solver-theme", next);
  drawTheme();
  if (chain[current]) draw();
}
function drawTheme() { $("theme").textContent = document.documentElement.dataset.theme === "ink" ? "Paper" : "Ink"; }

/* ---------- range editor ---------- */
function openRange(i) {
  editing = i;
  $("range-title").textContent = seatName(i, setup.names);
  drawRange();
  $("range-dialog").showModal();
}

function rangeText(range) {
  return meta.grid.filter(h => range[h] > 0).map(h => range[h] >= 0.9995 ? h : h + ":" + +range[h].toFixed(3)).join(", ");
}

function drawRange() {
  const range = setup.ranges[editing];
  $("weight-label").textContent = $("weight").value + "%";
  $("range-grid").replaceChildren(...meta.grid.map(h => {
    const w = range[h] || 0;
    const cell = el("div", {className: "cell" + (w ? "" : " dead")},
      el("div", {className: "bar"}, el("div", {className: "fill", style: "height:" + 100 * w + "%;background:" + ink(0.32)})),
      el("span", {className: "name", textContent: h}),
      el("span", {className: "value", textContent: w && w < 1 ? Math.round(100 * w) : ""}));
    const paint = () => {
      if (painting) range[h] = painting; else delete range[h];
      setup.preset = "";
      drawRange();
    };
    cell.onmousedown = e => {
      e.preventDefault();
      const chosen = $("weight").value / 100;
      painting = Math.abs((range[h] || 0) - chosen) < 1e-9 ? 0 : chosen;
      paint();
    };
    cell.onmouseenter = e => { if (e.buttons === 1 && painting !== null) paint(); };
    return cell;
  }));
  $("range-count").textContent = rangeCombos(range).toFixed(1) + " combos";
  $("range-text").value = rangeText(range);
}

function bindRange() {
  $("weight").oninput = () => { $("weight-label").textContent = $("weight").value + "%"; };
  $("range-all").onclick = () => { meta.grid.forEach(h => { setup.ranges[editing][h] = 1; }); setup.preset = ""; drawRange(); };
  $("range-none").onclick = () => { setup.ranges[editing] = {}; setup.preset = ""; drawRange(); };
  $("range-apply-text").onclick = () => {
    const next = {};
    for (const part of $("range-text").value.split(/[\s,]+/).filter(Boolean)) {
      const [hand, w = "1"] = part.split(":");
      const name = hand.length >= 2 ? hand[0].toUpperCase() + hand[1].toUpperCase() + (hand[2] || "").toLowerCase() : hand;
      if (!meta.grid.includes(name) || !(+w >= 0 && +w <= 1)) { $("range-count").textContent = "Unknown entry: " + part; return; }
      if (+w > 0) next[name] = +w;
    }
    setup.ranges[editing] = next;
    setup.preset = "";
    drawRange();
  };
  $("range-dialog").onclose = () => { painting = null; drawSetup(); };
  window.addEventListener("mouseup", () => { painting = null; brushing = false; });
}

/* ---------- solving ---------- */
function showError(text) {
  $("error").textContent = text || "";
  $("error").hidden = !text;
  if (text && setup.hidden) { setup.hidden = false; drawSpot(); }
}

/* Runs one solve. While it runs, the page asks ten times a second how many iterations are done. */
async function busy(label, work, budget) {
  const button = $("solve"), start = performance.now(), want = budget && budget.iterations;
  let done = null, asking = false;
  button.disabled = true;
  const show = () => {
    const time = ((performance.now() - start) / 1000).toFixed(1) + " s";
    const count = done === null ? "" : done.toLocaleString("en-US") + (want ? " / " + want.toLocaleString("en-US") : "");
    button.textContent = done === null ? "Solving " + time : count + " iterations";
    $("live-label").textContent = label;
    $("live-count").textContent = done === null ? "starting" : count;
    $("live-time").textContent = time + (budget && budget.seconds ? " of " + budget.seconds + " s" : "");
    const share = want ? (done || 0) / want : budget && budget.seconds ? (performance.now() - start) / 1000 / budget.seconds : 0;
    $("live-bar").style.width = 100 * Math.min(1, share) + "%";
  };
  const tick = setInterval(() => {
    show();
    if (asking) return;
    asking = true;
    api("/api/progress").then(r => { done = r.iterations === null ? done : r.iterations; }).catch(() => {}).finally(() => { asking = false; });
  }, 100);
  showError("");
  show();
  $("live").hidden = false;
  try {
    return await work();
  } catch (e) {
    showError(e.message);
  } finally {
    clearInterval(tick);
    $("live").hidden = true;
    button.disabled = false;
    button.textContent = "Solve";
  }
}

function limit() {
  return setup.stop === "iterations" ? {iterations: setup.iterations} : {seconds: setup.seconds};
}

function limitText() {
  return setup.stop === "iterations" ? setup.iterations + " iterations" : setup.seconds + " s";
}

async function solve() {
  if ($("solve").disabled) return;
  const request = {board: setup.board.join(""), pot: Math.round(setup.pot * 100), stack: Math.round(setup.stack * 100),
                   ranges: setup.ranges, tree: setup.tree, ...limit()};
  const again = fresh => busy("Solving the flop", () => api("/api/solve", {...request, fresh}), limit()).then(r => { if (r) open([], r, [...setup.names], again); });
  await again(false);
}

/* Later streets have their own stop setting; it starts as the flop's and is changed where the card is dealt. */
let later = null;

function laterLimit() {
  later = later || {stop: setup.stop, seconds: setup.seconds, iterations: setup.iterations};
  return later.stop === "iterations" ? {iterations: later.iterations} : {seconds: later.seconds};
}

function budgetOf(item) { return item.solve.street === "flop" ? limit() : laterLimit(); }

async function deal(path, card, exit) {
  const before = chain.slice(0, current + 1), parent = chain[current], budget = laterLimit();
  parent.exit = exit;
  const street = parent.solve.street === "flop" ? "turn" : "river";
  const again = fresh => busy("Solving the " + street + " " + card, () => api("/api/deal", {id: parent.solve.id, path, card, ...budget, fresh}), budget)
    .then(r => { if (r) open(before, r, parent.names, again); });
  await again(false);
}

async function reopen(id) {
  const item = recent().find(r => r.id === id);
  try { open([], await api("/api/solve?id=" + id), item ? item.names : [...setup.names]); } catch (e) { showError(e.message); }
}

const recent = () => { try { return JSON.parse(localStorage.getItem("solver-recent")) || []; } catch (e) { return []; } };

function remember(s, names) {
  const list = [{id: s.id, names, label: cardText(s.board) + "  " + names[0] + " v " + names[1] + "  " + bb(s.root.pot_start) + "bb"},
                ...recent().filter(r => r.id !== s.id)].slice(0, 15);
  localStorage.setItem("solver-recent", JSON.stringify(list));
  drawRecent();
}

function drawRecent() {
  $("recent").replaceChildren(el("option", {value: "", textContent: "Recent solves"}),
    ...recent().map(r => el("option", {value: r.id, textContent: r.label})));
}

function reset() { draft = brush = null; seat = null; pinned = hovered = isolate = null; isolateLock = false; filters = new Set(); }

function open(before, solveResult, names, again) {
  const item = {solve: solveResult, view: solveResult.view, accuracy: undefined, names, again};
  chain = [...before, item];
  current = chain.length - 1;
  reset();
  remember(solveResult, names);
  draw();
  if (solveResult.scope === "full" || solveResult.flop_ev) {
    api("/api/accuracy?id=" + solveResult.id).then(r => { item.accuracy = r.result; }).catch(() => { item.accuracy = null; })
      .finally(() => { if (chain[current] === item) drawFacts(); });
  } else item.accuracy = null;
}

/* ---------- node locks ---------- */
function startLock() {
  const item = chain[current];
  if (!item || draft) return;
  const v = item.view;
  seat = v.player;
  mode = "strategy";
  isolate = null; isolateLock = false; pinned = null;
  draft = {};
  brush = v.actions.map((_, k) => k === 0 ? 100 : 0);
  draw();
}

function paintLock(list) {
  const total = brush.reduce((a, b) => a + b, 0);
  if (!(total > 0)) return;
  for (const c of list) if (c.weight > 0) draft[c.hand] = brush.map(x => x / total);
}

async function sendLock(body, path) {
  const item = chain[current], before = chain.slice(0, current);
  const again = fresh => busy("Solving with the lock", () => api("/api/lock", {id: item.solve.id, ...body, ...budgetOf(item), fresh}), budgetOf(item))
    .then(async r => { if (r) { open(before, r, item.names, again); if (path) await go(path); } });
  await again(false);
}

/* Hold C on a locked solve to see the unlocked solve at the same decision; let go to come back. */
let held = null;
async function compare(on) {
  const item = chain[current];
  if (!on) {
    if (held) { held.item.view = held.view; held = null; draw(); }
    return;
  }
  if (held || draft || !item || !item.solve.origin || !item.solve.locks.length) return;
  const mine = held = {item, view: item.view};
  try {
    const other = await api("/api/node?id=" + item.solve.origin + "&path=" + encodeURIComponent(item.view.path) + "&filter=" + [...filters].join(","));
    if (held !== mine) return;
    item.view = other;
    draw();
  } catch (e) { if (held === mine) held = null; }
}

function drawLock(v, s) {
  const bar = $("lock");
  bar.hidden = !(draft || v.locked || held);
  bar.classList.toggle("held", !!held);
  if (bar.hidden) return;
  if (held) {
    bar.replaceChildren(el("b", {textContent: "Unlocked solve"}), "Same decision before your locks. Let go of C to return.");
    return;
  }
  if (!draft) {
    bar.replaceChildren(el("b", {textContent: "Locked"}), "This decision is held at a strategy you set. Everything else was solved around it.",
      el("span", {className: "grow"}),
      el("button", {textContent: "Hold C: unlocked", title: "Hold to see this decision in the unlocked solve",
        onpointerdown: () => compare(true), onpointerup: () => compare(false), onpointerleave: () => compare(false)}),
      el("button", {textContent: "Edit", onclick: startLock}),
      el("button", {textContent: "Unlock", onclick: () => sendLock({clear: [v.path]}, v.path)}));
    return;
  }
  const palette = colors(v.actions), n = Object.keys(draft).length;
  bar.replaceChildren(el("b", {textContent: "Lock"}), el("span", {textContent: "Brush"}),
    ...v.actions.map((a, k) => el("label", {className: "brush", title: a.label},
      el("span", {className: "sw", style: "background:" + palette[k]}),
      el("input", {type: "number", min: 0, max: 100, step: 5, value: brush[k], ariaLabel: a.label + " percent",
                   onchange: e => { brush[k] = Math.max(0, +e.target.value || 0); }}))),
    el("span", {className: "hint", textContent: "Click an action for 100%. Paint hands in the matrix" + (filters.size ? " (only the filtered combos change)." : ", or filter in Breakdown first.")}),
    el("span", {className: "grow"}),
    el("button", {textContent: filters.size ? "Paint filtered" : "Paint whole range", onclick: () => { paintLock(v.combos.filter(c => c.on)); draw(); }}),
    el("button", {textContent: "Cancel", onclick: () => { draft = brush = null; draw(); }}),
    el("button", {className: "primary", textContent: v.locked && !n ? "Keep lock" : "Lock and re-solve",
                  title: "Hands you did not paint stay at what they play now",
                  onclick: () => { const set = {[v.path]: draft}; draft = brush = null; v.locked && !n ? draw() : sendLock({set}, v.path); }}));
}

async function go(path) {
  const item = chain[current];
  try {
    item.view = await api("/api/node?id=" + item.solve.id + "&path=" + encodeURIComponent(path));
    reset();
    draw();
  } catch (e) { showError(e.message); }
}

/* ---------- the server does the analysis; the page asks again when the filter changes ---------- */
async function refresh() {
  const item = chain[current];
  try {
    item.view = await api("/api/node?id=" + item.solve.id + "&path=" + encodeURIComponent(item.view.path) + "&filter=" + [...filters].join(","));
  } catch (e) { showError(e.message); }
  draw();
}
function toggleFilter(key) { filters.has(key) ? filters.delete(key) : filters.add(key); refresh(); }
function clearFilters() { if (filters.size) { filters = new Set(); refresh(); } }

/* Only for the lock editor's preview of a strategy that is not solved yet. */
function stats(list, actions) {
  const out = {w: 0, eq: 0, ev: null, mix: null, n: list.length};
  let ev = 0, hasEv = false;
  const mix = new Array(actions).fill(0);
  for (const c of list) {
    out.w += c.weight;
    out.eq += c.weight * c.equity;
    if (c.ev != null) { ev += c.weight * c.ev; hasEv = true; }
    if (c.strategy) for (let k = 0; k < actions; k++) mix[k] += c.weight * c.strategy[k];
  }
  if (out.w > 0) {
    out.eq /= out.w;
    if (hasEv) out.ev = ev / out.w;
    if (list[0] && list[0].strategy) out.mix = mix.map(x => x / out.w);
  }
  return out;
}

const combosOf = (v, q) => q === v.player ? v.combos : v.other;

/* ---------- result ---------- */
function draw() {
  const item = chain[current];
  $("empty").hidden = !!item;
  $("solved").hidden = !item;
  if (!item) return;
  const {solve: s, names} = item;
  let v = item.view;
  if (draft) {
    const combos = v.combos.map(c => draft[c.hand] ? {...c, strategy: draft[c.hand]} : c), mix = stats(combos, v.actions.length).mix;
    v = {...v, combos, actions: v.actions.map((a, k) => ({...a, freq: mix ? mix[k] : a.freq}))};
    seat = v.player;
    mode = "strategy";
  }
  if (seat === null) seat = v.player;
  const acting = seat === v.player;
  if (mode === "ev" && (!v.has_ev || !acting)) mode = "strategy";
  if (mode === "strategy" && !acting) mode = "range";
  if (mode === "range" && acting) mode = "strategy";

  /* The hand so far, street by street: each card dealt, each action taken, then who acts now. */
  const row = [];
  const tint = code => code === "f" ? ACTION.fold : code === "x" || code === "c" ? ACTION.passive : BETS[3];
  const step = (h, locked, click) => el("div", {className: "step" + (locked ? " locked" : ""), style: "--tint:" + tint(h.code), onclick: click},
    el("small", {textContent: names[h.player]}), el("b", {textContent: h.label}));
  chain.slice(0, current + 1).forEach((c, i) => {
    const here = i === current, hist = here ? v.history : [...c.view.history, ...(c.exit ? [c.exit] : [])];
    const jump = path => () => { if (!here) { current = i; reset(); } go(path); };
    row.push(el("div", {className: "street", title: "Start of the " + c.solve.street, onclick: jump("")},
      el("small", {textContent: c.solve.street}),
      el("span", {}, ...cardsOf(c.solve.board).slice(i ? cardsOf(chain[i - 1].solve.board).length : 0).map(x => cardEl(x)))));
    hist.forEach((h, k) => {
      const path = hist.slice(0, k + 1).map(x => x.code).join(" ");
      // The action that left the street is not a decision to return to: it leads back to the one before it.
      const left = !here && c.exit && k === hist.length - 1;
      row.push(step(h, here && s.locks.includes(path), jump(left ? hist.slice(0, k).map(x => x.code).join(" ") : path)));
    });
  });
  row.push(el("div", {className: "step now"}, el("small", {textContent: "to act"}), el("b", {textContent: names[v.player]})));
  if (!draft && !v.locked) row.push(el("button", {className: "quiet", textContent: "Lock", title: "Set this decision's strategy yourself and solve the rest around it (L)", onclick: startLock}));
  $("line").replaceChildren(...row);
  drawFacts();
  drawLock(v, s);

  const palette = colors(v.actions);
  const chosen = v.analysis.filter;
  const freqs = !draft && chosen && chosen.mix ? chosen.mix : v.actions.map(a => a.freq);
  $("mixbar").replaceChildren(...v.actions.map((a, k) => el("div", {style: "width:" + 100 * freqs[k] + "%;background:" + palette[k], title: a.label + " " + pct(freqs[k])})).reverse());
  $("actions").replaceChildren(...v.actions.map((a, k) => {
    const ends = {fold: "ends hand", showdown: "showdown", allin: "all-in runout", deal: "deal " + (a.next.street || "next card"), node: names[1 - v.player] + " acts"}[a.next.type];
    const amount = a.amount ? bb(a.kind === "call" ? a.amount : a.added) + " bb" : "";
    const swatch = el("span", {className: "swatch", style: "background:" + palette[k], title: "Show only this action in the matrix"});
    swatch.onclick = e => {
      e.stopPropagation();
      isolateLock = !(isolateLock && isolate === k);
      isolate = isolateLock ? k : null;
      draw();
    };
    const box = el("div", {style: "--tint:" + palette[k], className: "action" + (a.next.type === "node" || a.next.type === "deal" ? "" : " terminal") + (isolate === k ? " isolated" : "")},
      el("div", {className: "top"}, swatch, a.label, el("span", {className: "key", textContent: k + 1})),
      el("div", {className: "freq"}, pct(freqs[k]).slice(0, -1), el("small", {textContent: "%"})),
      el("div", {className: "share"}, el("i", {style: "width:" + 100 * freqs[k] + "%"})),
      el("div", {className: "sub"}, amount ? amount + "  " : "", a.ev != null ? el("b", {title: "Average over the whole range if every hand took this action", textContent: "EV " + bb(a.ev)}) : null),
      el("div", {className: "sub", textContent: "→ " + ends}));
    if (draft) box.onclick = () => { brush = brush.map((_, j) => j === k ? 100 : 0); draw(); };
    else if (a.next.type === "node") box.onclick = () => go(a.next.path);
    else if (a.next.type === "deal") box.onclick = () => openDeal(a.next, {player: v.player, code: a.code, label: a.label});
    return box;
  }));

  const tab = (label, on, click, disabled, title) => el("button", {textContent: label, className: on ? "on" : "", onclick: click, disabled: !!disabled, title: title || ""});
  $("seats").replaceChildren(...[0, 1].map(q => tab(seatName(q, names), seat === q, () => { seat = q; pinned = hovered = null; draw(); })));
  $("modes").replaceChildren(
    acting ? tab("Strategy", mode === "strategy", () => { mode = "strategy"; draw(); }) : tab("Range", mode === "range", () => { mode = "range"; draw(); }),
    tab("EV", mode === "ev", () => { mode = "ev"; draw(); }, !v.has_ev || !acting, !v.has_ev ? "Needs a solve of the whole hand" : acting ? "" : "Shown for the player to act"),
    tab("Equity", mode === "equity", () => { mode = "equity"; draw(); }));
  $("filter-note").replaceChildren(...(chosen ? [el("button", {textContent: chosen.text + "  ×", title: "Clear filters (Esc)", onclick: clearFilters})] : []));
  $("csv").href = ("/api/export?format=csv&id=" + s.id + "&path=" + encodeURIComponent(v.path));
  $("json").href = ("/api/export?format=json&id=" + s.id);
  $("copy").onclick = () => copyRange(v);

  drawMatrix(v, palette);
  drawStrip(v, palette);
  $("inspect-tabs").replaceChildren(...PANELS.map(([id, label]) => tab(label, panel === id, () => { panel = id; draw(); })));
  drawPanel();
}

function drawFacts() {
  const item = chain[current];
  if (!item) return;
  const {solve: s, view: v, accuracy: acc} = item;
  const fact = (k, val, cls, title) => el("span", {className: cls || "", title: title || ""}, k + " ", el("b", {textContent: val}));
  const out = [fact("pot", bb(v.pot)), fact("stacks", bb(v.stack[0]) + " / " + bb(v.stack[1])),
               fact(s.cached ? "cached" : "solved", s.wall_s.toFixed(1) + "s"), fact("iterations", s.updates, s.few ? "warn" : "",
                    s.target ? "Solver iterations completed. This solve ran to a set iteration count." :
                    "Solver iterations completed in the " + s.seconds + " s time budget. More is better; a busy or slow machine gets fewer.")];
  const few = s.few;
  $("low").hidden = !few;
  if (few) $("low").replaceChildren(el("b", {textContent: s.updates + " iterations"}),
    "Too few for a settled strategy (this " + s.street + " normally gets " + s.usual + " or more). " +
    (s.target ? "Raise the iteration count." : "The machine was busy or the time budget is short. Raise it, or set an iteration count instead."),
    item.again ? el("button", {textContent: "Solve again", onclick: () => item.again(true)}) : null);
  if (s.flop_ev) {
    if (acc && acc.flop_gain_pct) out.push(fact("flop gain", acc.flop_gain_pct.map(x => x.toFixed(x < 1 ? 3 : 1)).join(" / ") + "% pot", Math.max(...acc.flop_gain_pct) > 0.5 ? "warn" : "",
      "What " + item.names[0] + " / " + item.names[1] + " could gain by changing only their flop play, with turn and river play held as solved. EV on this flop is priced against that same turn and river play. This is not exploitability of the whole hand."));
  } else if (s.scope !== "full") out.push(fact("EV", "n/a", "", "This is a " + s.street + "-only solve; the solver used for this spot does not price actions. Deal the turn for EVs from there on."));
  else if (acc === undefined) out.push(fact("expl", "…"));
  else if (acc && acc.exploitability_pct !== undefined) {
    const x = acc.exploitability_pct;
    out.push(fact("expl", x.toFixed(x < 1 ? 3 : 1) + "% pot", x > 0.5 ? "warn" : "",
      "Best-response gain against this strategy on the solved tree, as a share of the starting pot. Measured by the engine, not a certification." + (x > 0.5 ? " Not converged: give it more time." : "")));
  }
  if (s.locks.length) {
    const change = s.lock_change;
    out.push(fact(s.locks.length + (s.locks.length > 1 ? " locks" : " lock"),
      change ? change.map(x => (x >= 0 ? "+" : "") + bb(x)).join(" / ") + " bb" : "on", "",
      change ? "EV of " + item.names[0] + " / " + item.names[1] + " at the start of this street, against the same spot solved with nothing locked." : "This solve holds decisions at strategies you set."));
  }
  $("facts").replaceChildren(...out);
}

function drawMatrix(v, palette) {
  const cells = v.grids[seat], byClass = Array.from({length: 169}, () => []);
  let agg = v.analysis.cells[seat];
  if (draft) {
    for (const c of v.combos) if (c.on) byClass[c.cls].push(c);
    agg = byClass.map(list => stats(list, v.actions.length));
  }
  const [lo, hi] = v.analysis.ev_range || [0, 0];
  $("matrix").replaceChildren(...cells.map((g, i) => {
    const a = agg[i], available = g.weight > 0 ? g.combos / g.weight : 0;
    const height = available ? Math.min(1, a.w / available) : 0;
    let background = ink(0.3), value = "";
    if (mode === "strategy" && a.mix) {
      let at = 0;
      const stops = [];
      for (let k = a.mix.length - 1; k >= 0; k--) {
        const color = isolate === null || isolate === k ? palette[k] : "transparent";
        stops.push(color + " " + 100 * at + "% " + 100 * (at + a.mix[k]) + "%");
        at += a.mix[k];
      }
      background = "linear-gradient(to right," + stops.join(",") + ")";
      if (isolate !== null && a.w > 0) value = Math.round(100 * a.mix[isolate]);
    } else if (mode === "ev" && a.ev != null) {
      background = ink(hi > lo ? (a.ev - lo) / (hi - lo) : 0.5);
      value = bb(a.ev);
    } else if (mode === "equity" && a.w > 0) {
      background = ink(a.eq);
      value = Math.round(100 * a.eq);
    } else if (mode === "range" && g.weight > 0 && g.weight < 0.995) value = Math.round(100 * g.weight);
    const live = g.combos > 0.0005;
    const cell = el("div", {className: "cell" + (live ? "" : " dead") + (live && a.w <= 0.0005 ? " off" : "") + ((pinned ?? hovered) === i ? " hover" : "")},
      el("div", {className: "bar"}, el("div", {className: "fill", style: "height:" + 100 * height + "%;background:" + background})),
      el("span", {className: "name", textContent: g.hand}), el("span", {className: "value", textContent: a.w > 0.0005 ? value : ""}));
    cell.onmouseenter = () => { if (pinned === null && live) { hovered = i; if (panel === "hand" || panel === "graph") drawPanel(); } };
    if (draft) {
      const paint = () => { paintLock(byClass[i]); draw(); };
      cell.onmousedown = e => { e.preventDefault(); if (live) { brushing = true; paint(); } };
      cell.onmouseenter = e => { if (brushing && e.buttons === 1 && live) paint(); };
      return cell;
    }
    cell.onclick = () => { if (!live) return; pinned = pinned === i ? null : i; hovered = null; panel = "hand"; draw(); };
    return cell;
  }));
  $("matrix").onmouseleave = () => { if (hovered !== null) { hovered = null; if (panel === "hand" || panel === "graph") drawPanel(); } };
}

/* Every combo of the player to act, strongest on the left. Column height is the action mix, the line is equity. */
function drawStrip(v, palette) {
  const canvas = $("strip"), ratio = window.devicePixelRatio || 1;
  const width = canvas.clientWidth, height = canvas.clientHeight || 64;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const g = canvas.getContext("2d");
  g.scale(ratio, ratio);
  g.clearRect(0, 0, width, height);
  const list = v.analysis.strip;
  if (!list.length) return;
  const points = [];
  for (const [start, share, equity, on, strategy] of list) {
    const x = width * start, w = width * share;
    let y = height;
    g.globalAlpha = on ? 1 : 0.13;
    for (let k = 0; k < strategy.length; k++) {
      if (isolate === null || isolate === k) {
        g.fillStyle = palette[k];
        g.fillRect(x, y - height * strategy[k], w + 0.5, height * strategy[k]);
      }
      y -= height * strategy[k];
    }
    points.push([x + w / 2, height * (1 - equity)]);
  }
  g.globalAlpha = 1;
  const css = getComputedStyle(document.documentElement);
  for (const [color, lineWidth] of [[css.getPropertyValue("--inverse"), 3.5], [css.getPropertyValue("--ink"), 1.5]]) {
    g.strokeStyle = color;
    g.lineWidth = lineWidth;
    g.beginPath();
    points.forEach(([px, py], i) => i ? g.lineTo(px, py) : g.moveTo(px, py));
    g.stroke();
  }
  $("strip-note").textContent = "All " + list.length + " combos of " + chain[current].names[v.player] + ", strongest on the left. Colour is the action mix, the line is equity against the other range.";
}

function mixBar(mix, palette) {
  return el("div", {className: "mix"}, ...mix.map((x, k) => el("div", {style: "width:" + 100 * x + "%;background:" + palette[k]})).reverse());
}

/* Shrinks a panel's content until it fits, so nothing needs a scroll bar. */
function fit(box) {
  const kids = [...box.children];
  kids.forEach(k => { k.style.zoom = ""; });
  for (let i = 0, zoom = 1; i < 3 && box.scrollHeight > box.clientHeight + 1 && zoom > 0.55; i++) {
    zoom = Math.max(0.55, zoom * box.clientHeight / box.scrollHeight - 0.01);
    kids.forEach(k => { k.style.zoom = zoom; });
  }
}

function drawPanel() {
  const item = chain[current];
  if (!item) return;
  const {view: v, names} = item;
  const palette = colors(v.actions);
  const out = panel === "hand" ? handPanel(v, names, palette) : panel === "breakdown" ? breakdownPanel(v, names, palette)
    : panel === "ranges" ? rangesPanel(v, names) : panel === "runouts" ? runoutsPanel(item, v, names) : graphPanel(v, names);
  $("inspect").replaceChildren(...out);
  fit($("inspect"));
}

const th = (text, n) => el("th", {className: n ? "n" : "", textContent: text});
const td = (text, n) => el("td", {className: n === false ? "" : "n", textContent: text});

function handPanel(v, names, palette) {
  const index = pinned ?? hovered, acting = seat === v.player, out = [];
  if (index === null) {
    const me = v.summary[v.player];
    out.push(el("p", {className: "title", textContent: names[v.player] + " to act"}),
      el("p", {className: "lede"}, el("b", {textContent: me.combos.toFixed(1)}), " combos   equity ", el("b", {textContent: me.equity != null ? pct(me.equity) : "n/a"}),
        "   EV ", el("b", {textContent: me.ev != null ? bb(me.ev) + " bb" : "n/a"})));
    out.push(el("table", {className: "data"}, el("thead", {}, el("tr", {}, th("Action"), th("Freq"), th("Combos"), th("EV, bb"))),
      el("tbody", {}, ...v.actions.map((a, k) => el("tr", {},
        el("td", {}, el("span", {className: "sw", style: "background:" + palette[k]}), a.label), td(pct(a.freq)),
        td((a.freq * me.combos).toFixed(1)), td(a.ev != null ? bb(a.ev) : "n/a"))))));
    out.push(el("p", {className: "note", textContent: "Hover a hand to see its combos, click to pin it. In each cell, the bar's height is how much of the hand is still in range. " +
      (v.has_ev ? "EV is chips won from this decision on, pot included, in big blinds." + (chain[current].solve.flop_ev ? " Turn and river play are held as the solver left them." : "") : "EV needs a solve of the whole hand; this solve covers this street only.")}));
    return out;
  }
  const g = v.grids[seat][index];
  const combos = combosOf(v, seat).filter(c => c.cls === index);
  const st = {w: g.combos, eq: g.equity, ev: g.ev};
  out.push(el("p", {className: "title", textContent: g.hand}),
    el("p", {className: "lede"}, el("b", {textContent: g.combos.toFixed(2)}), " combos   equity ", el("b", {textContent: st.w ? pct(st.eq) : "n/a"}),
      ...(st.ev != null ? ["   EV ", el("b", {textContent: bb(st.ev) + " bb"})] : []), pinned !== null ? "   pinned" : ""));
  const head = [th("Combo"), th("In"), ...(acting ? [th(""), ...v.actions.map(a => th(a.label))] : []), th("Eq"), ...(acting && v.has_ev ? [th("EV")] : []), th("Made / draw")];
  const rows = combos.map(c => el("tr", {className: c.on ? "" : "zero"},
    el("td", {}, ...cardsOf(c.hand).map(x => cardEl(x, true))), td(pct(c.weight)),
    ...(acting ? [el("td", {}, mixBar(c.strategy, palette)), ...c.strategy.map((p, k) => el("td", {className: "n" + (p < 0.0005 ? " zero" : "")}, pct(p), c.action_ev && c.action_ev[k] != null ? el("small", {textContent: bb(c.action_ev[k])}) : null))] : []),
    td(pct(c.equity)), ...(acting && v.has_ev ? [td(bb(c.ev))] : []),
    el("td", {textContent: v.made[c.made] + (v.draws.length && c.draw < v.draws.length - 1 ? ", " + v.draws[c.draw].toLowerCase() : "")})));
  out.push(el("div", {className: "scroll"}, el("table", {className: "data"}, el("thead", {}, el("tr", {}, ...head)), el("tbody", {}, ...rows))));
  if (acting && v.has_ev) out.push(el("p", {className: "note", textContent: "Under each frequency: EV in bb of taking that action with the combo."}));
  return out;
}

function breakdownPanel(v, names, palette) {
  const acting = seat === v.player;
  const out = [el("p", {className: "title", textContent: names[seat] + " by hand type"}),
    el("p", {className: "lede", textContent: "Click a row to filter the matrix and the action frequencies to it."})];
  for (const group of v.analysis.groups) {
    const rows = group.rows.map(r => {
      const st = r.seats[seat];
      if (st.w <= 0.0005) return null;
      const row = el("tr", {className: "pick" + (r.picked ? " picked" : "")},
        el("td", {textContent: r.label}),
        el("td", {className: "n"}, el("div", {className: "share"}, pct(st.share), el("i", {style: "width:" + Math.max(1, 46 * st.share) + "px"}))),
        td(st.w.toFixed(1)), ...(acting ? [el("td", {}, mixBar(st.mix, palette))] : []), td(pct(st.eq)),
        ...(acting && v.has_ev ? [td(bb(st.ev))] : []));
      row.onclick = () => toggleFilter(r.key);
      return row;
    });
    out.push(el("h3", {textContent: group.title}), el("table", {className: "data"},
      el("thead", {}, el("tr", {}, th(""), th("Of range"), th("Combos"), ...(acting ? [th("Strategy")] : []), th("Eq"), ...(acting && v.has_ev ? [th("EV")] : []))),
      el("tbody", {}, ...rows.filter(Boolean))));
  }
  return out;
}

function rangesPanel(v, names) {
  const totals = v.analysis.totals;
  const out = [el("p", {className: "title", textContent: names[0] + " against " + names[1]}),
    el("p", {className: "lede"}, "equity ", el("b", {textContent: pct(v.summary[0].equity ?? 0) + " / " + pct(v.summary[1].equity ?? 0)}),
      "   combos ", el("b", {textContent: totals[0].w.toFixed(1) + " / " + totals[1].w.toFixed(1)}))];
  for (const {title, rows, top} of v.analysis.groups) {
    const grid = el("div", {className: "versus"},
      el("span", {}), el("span", {className: "head l", textContent: "OOP " + names[0]}), el("span", {}), el("span", {className: "head", textContent: "IP " + names[1]}), el("span", {}));
    rows.forEach(({label, seats}) => {
      const a = seats[0].share, b = seats[1].share;
      grid.append(el("span", {className: "n l num", textContent: pct(a)}),
        el("span", {className: "track l"}, el("i", {style: "width:" + 100 * a / top + "%"})),
        el("span", {className: "name", textContent: label}),
        el("span", {className: "track r"}, el("i", {style: "width:" + 100 * b / top + "%"})),
        el("span", {className: "n num", textContent: pct(b)}));
    });
    out.push(el("h3", {textContent: title}), grid);
  }
  out.push(el("p", {className: "note", textContent: "Share of each player's range in every group at this decision. A longer bar in the top equity rows is the nut advantage."}));
  return out;
}

function graphPanel(v, names) {
  const W = 420, H = 260, L = 30, B = 20, T = 8, R = 8;
  const X = p => L + (W - L - R) * p, Y = e => T + (H - T - B) * (1 - e);
  const root = svg("svg", {viewBox: "0 0 " + W + " " + H, class: "graph"});
  const line = getComputedStyle(document.documentElement).getPropertyValue("--line"), inkColor = getComputedStyle(document.documentElement).getPropertyValue("--ink");
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    root.append(svg("line", {x1: X(0), x2: X(1), y1: Y(t), y2: Y(t), stroke: line, "stroke-width": t === 0.5 ? 1 : 0.5}),
      svg("line", {x1: X(t), x2: X(t), y1: Y(0), y2: Y(1), stroke: line, "stroke-width": 0.5}));
    const y = svg("text", {x: L - 5, y: Y(t) + 3, "text-anchor": "end"}); y.textContent = Math.round(100 * t);
    const x = svg("text", {x: X(t), y: H - 6, "text-anchor": "middle"}); x.textContent = Math.round(100 * t);
    root.append(y, x);
  }
  const marked = pinned ?? hovered;
  [0, 1].forEach(q => {
    const points = [], dots = [];
    for (const [mid, equity, cls] of v.analysis.curves[q]) {
      points.push(X(mid).toFixed(1) + "," + Y(equity).toFixed(1));
      if (q === seat && cls === marked) dots.push([X(mid), Y(equity)]);
    }
    root.append(svg("polyline", {points: points.join(" "), fill: "none", stroke: inkColor, "stroke-width": q === seat ? 2 : 1.2, "stroke-dasharray": q ? "5 3" : "none"}));
    for (const [x, y] of dots) root.append(svg("circle", {cx: x, cy: y, r: 3.5, fill: inkColor}));
  });
  const key = q => el("span", {}, svg("svg", {width: 28, height: 8}, svg("line", {x1: 0, x2: 28, y1: 4, y2: 4, stroke: inkColor, "stroke-width": 2, "stroke-dasharray": q ? "5 3" : "none"})), seatName(q, names));
  return [el("p", {className: "title", textContent: "Equity distribution"}),
    el("p", {className: "lede", textContent: "Each range sorted from its weakest hand (left) to its strongest (right)."}),
    root, el("div", {className: "legend"}, key(0), key(1)),
    el("p", {className: "note", textContent: "Across: percentile within the player's own range. Up: equity against the other range. The higher line on the right has the nut advantage; the higher line through the middle has the stronger range overall. Hover a hand in the matrix to mark its combos."})];
}

/* ---------- runout report ---------- */
let reportMetric = "equity";
const reportLimit = () => ({seconds: setup.reportSeconds || 3});

async function loadReport(item, path, label, start) {
  try {
    const data = await api("/api/report", {id: item.solve.id, path, ...reportLimit(), start});
    item.report = {path, label, data};
    if (chain[current] === item && panel === "runouts") drawPanel();
    if (data.running) setTimeout(() => { if (item.report && item.report.path === path) loadReport(item, path, label, false); }, 700);
  } catch (e) { showError(e.message); }
}

function runoutsPanel(item, v, names) {
  const out = [el("p", {className: "title", textContent: "Runouts"})];
  const lines = v.actions.filter(a => a.next.type === "deal");
  const r = item.report;
  if (item.solve.street === "river") return [...out, el("p", {className: "lede", textContent: "There is no card left to come on the river."})];
  const seconds = el("input", {type: "number", min: meta.min_seconds, max: 60, step: "any", value: setup.reportSeconds || 3, ariaLabel: "Seconds per card",
    onchange: e => { setup.reportSeconds = Math.min(60, Math.max(meta.min_seconds, +e.target.value || 3)); save(); drawPanel(); }});
  out.push(el("p", {className: "lede"}, "Solves the next street for every card that can come and compares them. Up to ", seconds, " s per card."));
  if (lines.length) out.push(el("div", {className: "report-lines"}, ...lines.map(a => {
    const path = a.next.path, on = r && r.path === path;
    return el("button", {className: on ? "on" : "", textContent: "After " + a.label.toLowerCase(), onclick: () => loadReport(item, path, a.label, true)});
  })));
  else if (!r) out.push(el("p", {className: "note", textContent: "Go to a decision where an action ends the street (it is marked “deal”), then start the report from here."}));
  if (!r) return out;
  const d = r.data, good = d.cards.filter(c => !c.error);
  out.push(el("p", {className: "lede"}, el("b", {textContent: d.done + " / " + d.total}), " cards solved" + (d.running ? "…  " : "  "),
    d.running ? el("button", {className: "quiet", textContent: "Stop", onclick: () => api("/api/report", {id: item.solve.id, path: r.path, ...reportLimit(), stop: true})})
      : d.done < d.total ? el("button", {className: "quiet", textContent: "Continue", onclick: () => loadReport(item, r.path, r.label, true)}) : null));
  if (!good.length) return out;
  const q = seat ?? v.player, hasEv = !!d.metrics.ev[q];
  if (reportMetric === "ev" && !hasEv) reportMetric = "equity";
  const value = c => reportMetric === "ev" ? c.ev[q] : reportMetric === "bet" ? c.bet : c.equity[q];
  const m = reportMetric === "bet" ? d.metrics.bet : d.metrics[reportMetric][q];
  const text = x => reportMetric === "ev" ? bb(x) : Math.round(100 * x);
  const lo = m.low, hi = m.high;
  const tab = (id, label, disabled) => el("button", {textContent: label, className: reportMetric === id ? "on" : "", disabled: !!disabled, onclick: () => { reportMetric = id; drawPanel(); }});
  const first = names[good[0].player];
  out.push(el("div", {className: "tabs"}, tab("equity", names[q] + " equity"), tab("ev", names[q] + " EV", !hasEv), tab("bet", first + " bets")));
  const by = Object.fromEntries(d.cards.map(c => [c.card, c]));
  const detail = el("p", {className: "note report-detail", textContent: "Hover a card for its numbers. Click to open its solve."});
  const grid = el("div", {className: "report"});
  for (const s of SUITS) for (const rank of RANKS) {
    const c = by[rank + s], cell = el("div", {className: "rc " + s + (c && !c.error ? "" : " dead")}, el("span", {className: "name", textContent: rank + SUIT_SIGN[s]}));
    if (c && c.error) cell.title = c.error;
    if (c && !c.error) {
      const palette = colors(c.actions), x = value(c);
      cell.style.background = ink(0.08 + 0.5 * (hi > lo ? (x - lo) / (hi - lo) : 0.5));
      cell.append(el("span", {className: "value", textContent: text(x)}), mixBar(c.actions.map(a => a.freq), palette));
      cell.onmouseenter = () => detail.replaceChildren(el("b", {textContent: cardText(c.card)}), "  equity " + pct(c.equity[0]) + " / " + pct(c.equity[1]),
        hasEv ? "  EV " + bb(c.ev[0]) + " / " + bb(c.ev[1]) + " bb" : "", "  " + names[c.player] + ": " + c.actions.map(a => a.label + " " + pct(a.freq)).join(", "),
        "  " + c.iterations + " iterations" + (c.of !== c.card ? "  (same as " + cardText(c.of) + " up to suits)" : ""));
      cell.onclick = () => deal(r.path, c.card, reportLimit());
    }
    grid.append(cell);
  }
  out.push(grid, detail);
  const list = cs => cs.map(c => cardText(c.card) + " " + text(c.value)).join("  ");
  out.push(el("table", {className: "data"}, el("tbody", {},
    el("tr", {}, td("Average over cards", false), td(text(m.mean) + (reportMetric === "ev" ? " bb" : "%"))),
    el("tr", {}, td("Highest", false), td(list(m.highest))),
    el("tr", {}, td("Lowest", false), td(list(m.lowest))))));
  out.push(el("p", {className: "note", textContent: "After " + r.label.toLowerCase() + ". Rows are suits, columns are ranks. The number and the shade follow the tab above (" + names[0] + " / " + names[1] +
    " in the hover line); the bar is " + first + "'s first action on that card. Cards that differ only by a suit the board does not use are solved once. Only the numbers are kept, so opening a card solves it again."}));
  return out;
}

function copyRange(v) {
  const text = seat === v.player && isolate !== null ? v.analysis.action_text[isolate] : v.analysis.range_text[seat];
  const done = () => { $("copy").textContent = "Copied"; setTimeout(() => { $("copy").textContent = "Copy range"; }, 1200); };
  if (navigator.clipboard) navigator.clipboard.writeText(text).then(done, () => prompt("Range", text));
  else prompt("Range", text);
}

function drawDealLimit() {
  laterLimit();
  const timed = later.stop === "seconds", box = $("deal-amount");
  $("deal-stop").value = later.stop;
  box.min = timed ? meta.min_seconds : 1;
  box.max = timed ? meta.max_seconds : meta.max_iterations;
  box.step = timed ? "any" : 1;
  box.value = timed ? later.seconds : later.iterations;
}

function readDealLimit() {
  const timed = later.stop === "seconds", x = parseFloat($("deal-amount").value);
  if (isFinite(x)) {
    if (timed) later.seconds = Math.min(meta.max_seconds, Math.max(meta.min_seconds, Math.round(x * 10) / 10));
    else later.iterations = Math.min(meta.max_iterations, Math.max(1, Math.round(x)));
  }
  drawDealLimit();
}

function openDeal(next, exit) {
  const item = chain[current];
  $("deal-title").textContent = "Deal the " + next.street;
  $("deal-limit-label").textContent = "Stop the " + next.street + " solve after";
  drawDealLimit();
  $("deal-stop").onchange = e => { later.stop = e.target.value; drawDealLimit(); };
  $("deal-amount").onchange = readDealLimit;
  $("deal-deck").replaceChildren(...deckButtons([], card => { readDealLimit(); $("deal-dialog").close(); deal(next.path, card, exit); }, cardsOf(item.solve.board)));
  $("deal-dialog").showModal();
}

/* ---------- keyboard ---------- */
function bindKeys() {
  window.addEventListener("keydown", e => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); return solve(); }
    if (e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(document.activeElement.tagName) && document.activeElement.type !== "range") return;
    const item = chain[current], key = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    if (key === "c") { if (!e.repeat) compare(true); return; }
    if (held) return;
    if (key === "t") return toggleTheme();
    if (key === "[") return toggleSetup();
    if (!item) return;
    if (draft) { if (key === "Escape") { draft = brush = null; draw(); } return; }
    if (key === "l") return item.view.locked ? undefined : startLock();
    const v = item.view;
    if (/^[1-9]$/.test(key)) {
      const a = v.actions[+key - 1];
      if (a && a.next.type === "node") go(a.next.path);
      else if (a && a.next.type === "deal") openDeal(a.next, {player: v.player, code: a.code, label: a.label});
    } else if (key === "Backspace") {
      e.preventDefault();
      if (v.history.length) go(v.history.slice(0, -1).map(h => h.code).join(" "));
      else if (current > 0) { current -= 1; reset(); draw(); }
    } else if (key === "w") { seat = 1 - seat; pinned = hovered = null; draw(); }
    else if (key === "s") { mode = seat === v.player ? "strategy" : "range"; draw(); }
    else if (key === "e") { mode = "ev"; draw(); }
    else if (key === "q") { mode = "equity"; draw(); }
    else if ("hbrgu".includes(key)) { panel = {h: "hand", b: "breakdown", r: "ranges", g: "graph", u: "runouts"}[key]; draw(); }
    else if (key === "Escape") { pinned = isolate = null; isolateLock = false; draw(); clearFilters(); }
  });
  window.addEventListener("keyup", e => { if (e.key.toLowerCase() === "c") compare(false); });
  window.addEventListener("blur", () => compare(false));
  window.addEventListener("resize", () => { fit(document.querySelector("aside")); if (chain[current]) draw(); });
}

/* ---------- start ---------- */
(async function start() {
  meta = await api("/api/presets");
  try { setup = JSON.parse(localStorage.getItem("solver-setup")); } catch (e) { setup = null; }
  if (!setup || !setup.tree || !setup.ranges) {
    setup = {board: ["As", "Kd", "7c"], tree: JSON.parse(JSON.stringify(meta.trees[0].tree)), treePreset: meta.trees[0].id,
             seconds: meta.default_seconds};
    applyPreset((meta.presets.find(p => p.id === "6max-250-BTN-srp") || meta.presets[0]).id);
  }
  setup.iterations = setup.iterations || 500;
  setup.hidden = false;
  drawTheme();
  drawRecent();
  bindSetup();
  bindRange();
  bindKeys();
  drawSetup();
})().catch(e => showError(e.message));
