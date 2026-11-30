// Character Workshop, Race tab: the joint check, the cut's middle step. The fit proposes a rig for the approved
// figure (character.cut_proposal, CPU), Eric drags the joints he sees are off over the cut's overlay, each release
// re-cuts that view without saving (character.cut_preview), and Save joints keeps them for the cut
// (character.save_cut_joints). Joints are in rig px (0..576); the overlay is the 1152 px canvas, drawn at rig scale.
import { get, post } from "../api.js";
import { loadImg, wheelFactor, zoomAt } from "../canvas.js";
// <imports>
import { $, RIG, esc, guard, jobs, onJobsDone } from "./common.js";
import { renderRaceGrid } from "./races.js";
// </imports>
const VIEWS = ["front", "back"], LIMB = ["pivot", "mid", "end", "tip"], BODY = ["neck", "pelvis", "crotch"];
const WORDS = { arm: { pivot: "shoulder", mid: "elbow", end: "wrist", tip: "hand tip" },
                leg: { pivot: "hip", mid: "knee", end: "ankle", tip: "foot tip" } };
const JCC = { bone: "rgba(40,150,230,.95)", fit: "#6fcf8a", moved: "#ff8a3d", body: "#f4d35e", ghost: "rgba(255,255,255,.55)" };
// the open editor: build, per view the fit's joints, Eric's saved entry, the joints being edited, undo, last preview
const JC = { build: null, doc: null, view: "front", fit: {}, saved: {}, J: {}, good: {}, undo: {}, pv: {}, side: {},
             run: {}, again: {}, vw: { z: 1, ox: 0, oy: 0 }, drag: null, pan: null, hover: null, wait: null, note: "" };
const STATE = {};   // per build, what the Cut row says (filled when the editor has loaded it this session)

const clone = (o) => JSON.parse(JSON.stringify(o));
const pt = (J, name) => { const [k, j] = name.split("."); return j ? J[k][j] : J[k]; };
const setPt = (J, name, p) => { const [k, j] = name.split("."); if (j) J[k][j] = p; else J[k] = p; };
const names = (J) => [...Object.keys(J).filter(k => !BODY.includes(k)).flatMap(k => LIMB.map(j => `${k}.${j}`)), ...BODY.filter(n => J[n])];
const movedOf = (J, F) => names(J).filter(n => F && pt(F, n) && Math.hypot(pt(J, n)[0] - pt(F, n)[0], pt(J, n)[1] - pt(F, n)[1]) > 0.1);
const same = (a, b) => !!a && !!b && movedOf(a, b).length === 0;
const base = (v) => (JC.saved[v] ? JC.saved[v].joints : JC.fit[v]);   // what "unsaved" compares against
const dirty = (v) => !!JC.J[v] && !same(JC.J[v], base(v));

/** Plain words for a joint, "left" / "right" as seen in the picture (from where the fit put the limb, per view). */
function label(v, name) {
  const [k, j] = name.split("."); if (!j) return k;
  const F = JC.fit[v] || JC.J[v], kind = k.startsWith("leg") ? "leg" : "arm";
  const other = Object.keys(F).find(o => o !== k && o.startsWith(kind));
  const side = other ? (F[k].pivot[0] < F[other].pivot[0] ? "left" : "right") : "";
  return `${side} ${WORDS[kind][j] || j}`.trim();
}

// ------------------------------------------------------------------ the Cut row's line
/** The Cut row's line for a build: not checked / not fitted / fitted / nudged, per view. */
function cutState(build) {
  const s = STATE[build];
  if (!s) return `<span class="hint" data-jcstate="${build}">joints: Check joints shows the fit and lets you nudge it</span>`;
  return `<span class="hint" data-jcstate="${build}">joints: ${VIEWS.map(v => {
    const d = s[v] || {};
    if (!d.ready) return `${v} not fitted yet`;
    if (d.saved) return `${v} <span style="color:var(--accent)">nudged (${d.saved.moved.length} joint${d.saved.moved.length === 1 ? "" : "s"} moved)</span>${d.saved_on_this === false ? " on an older fit" : ""}`;
    return `${v} fitted`; }).join(" · ")}</span>`;
}
function keepState(doc) {
  STATE[doc.build] = Object.fromEntries(VIEWS.map(v => [v, { ready: doc.views[v].ready, saved: doc.views[v].saved, saved_on_this: doc.views[v].saved_on_this }]));
}
const refreshRow = () => renderRaceGrid();   // the Cut row's line (the grid sits behind the panel)

// ------------------------------------------------------------------ open, wait for the fit, load a view
function shell() {   // the panel's markup, built once
  const p = $("jc"); if (p.dataset.built) return; p.dataset.built = "1";
  p.innerHTML = `<div class="jcbar"><b id="jcTitle"></b>
      <span class="jcviews">${VIEWS.map(v => `<button data-jcview="${v}">${v}</button>`).join("")}</span>
      <button id="jcUndo" title="Undo the last move (Ctrl+Z)">Undo</button>
      <button id="jcReset" title="Put every joint of this view back where the fit had it">Reset to the fit</button>
      <button id="jcSave" class="primary" title="The cut will use these joints for this approved figure">Save joints</button>
      <button id="jcClear" title="Forget the saved joints of this view: the cut uses the fit again">Clear saved</button>
      <span id="jcMsg" class="jcmsg"></span><button id="jcClose" style="margin-left:auto">Close</button></div>
    <div class="jcbody"><div class="jcstage" id="jcStage"><canvas id="jcCv"></canvas>
        <div class="jczoom"><button id="jcIn" title="Zoom in (+)">+</button><button id="jcOut" title="Zoom out (−)">−</button><button id="jcFit" title="Whole figure (0)">fit</button></div>
        <div id="jcBusy" class="jcbusy" hidden></div><div id="jcWait" class="jcwait" hidden></div></div>
      <div class="jcside"><div class="hint">Drag a joint; the cut is redone on release. Wheel or +/− zooms, drag the
          picture (or right / middle button) to pan. Orange: moved by you, the faint ring is where the fit had it.</div>
        <div class="jcposed"><img id="jcPosed" alt=""><div class="hint">a walk frame from these parts</div></div>
        <div id="jcInfo" class="hint"></div><div id="jcList" class="jclist"></div></div></div>
    <div id="jcAsk" class="jcask" hidden><div><p>Unsaved moves on <b id="jcAskWhat"></b>. Close anyway?</p>
      <div class="row" style="margin:0;justify-content:flex-end"><button id="jcAskKeep">Keep editing</button><button id="jcAskGo" class="primary">Discard and close</button></div></div></div>`;
  p.querySelectorAll("[data-jcview]").forEach(b => b.onclick = guard(() => showView(b.dataset.jcview)));
  $("jcUndo").onclick = guard(undo); $("jcReset").onclick = guard(resetFit); $("jcSave").onclick = guard(save);
  $("jcClear").onclick = guard(clearSaved); $("jcClose").onclick = () => close(false);
  $("jcAskKeep").onclick = () => { $("jcAsk").hidden = true; }; $("jcAskGo").onclick = () => close(true);
  $("jcIn").onclick = () => zoomBy(1.4); $("jcOut").onclick = () => zoomBy(1 / 1.4); $("jcFit").onclick = () => { Object.assign(JC.vw, { z: 1, ox: 0, oy: 0 }); draw(); };
  wire(); window.addEventListener("resize", () => { if (isOpen()) { size(); draw(); } });
}
const isOpen = () => !$("jc").hidden;

/** Open the joint check for a build (the Cut row's "Check joints"): fit when needed, then the first fitted view. */
async function openJoints(build) {
  shell();
  Object.assign(JC, { build, doc: null, fit: {}, saved: {}, J: {}, good: {}, undo: { front: [], back: [] }, pv: {}, side: {},
                      run: {}, again: {}, drag: null, pan: null, hover: null, note: "" });
  Object.assign(JC.vw, { z: 1, ox: 0, oy: 0 });
  $("jcTitle").textContent = `Check joints · ${build}`; $("jc").hidden = false; $("jcAsk").hidden = true; document.body.style.overflow = "hidden";
  size(); draw(); await proposal();
}
async function proposal() {   // ask for the fit; while a view isn't fitted, its job runs and the jobs poll calls back
  const doc = await post("character.cut_proposal", { build: JC.build });
  if (!isOpen() || doc.build !== JC.build) return;
  JC.doc = doc; keepState(doc); refreshRow();
  for (const v of VIEWS) { const d = doc.views[v];
    if (d.ready) { JC.fit[v] = d.joints; JC.saved[v] = d.saved; } }
  JC.wait = doc.ready ? null : { job: doc.job, since: JC.wait ? JC.wait.since : Date.now() };
  const first = VIEWS.find(v => doc.views[v].ready);
  if (first && !JC.J[JC.view]) await showView(doc.views[JC.view].ready ? JC.view : first);
  else { buttons(); draw(); }
  waitLine();
}
function waitLine() {   // "fitting the rig…" over the picture while a view isn't fitted
  const w = $("jcWait"), d = JC.doc;
  if (!JC.wait || !d) { w.hidden = true; return; }
  const job = jobs.find(j => j.id === JC.wait.job), s = Math.round((Date.now() - JC.wait.since) / 1000);
  if (job && job.status === "failed") { w.hidden = false; w.innerHTML = `<span style="color:var(--bad)">the fit failed: ${esc(job.error || "")}</span>`; JC.wait = null; return; }
  const todo = VIEWS.filter(v => !d.views[v].ready);
  w.hidden = !!JC.J[JC.view] && d.views[JC.view].ready;
  w.textContent = `fitting the rig (about 40 s per view; ${todo.join(" and ")} to go) … ${s} s`;
}
setInterval(() => { if (JC.wait && isOpen()) waitLine(); }, 1000);
onJobsDone.push(async () => { if (JC.wait && isOpen()) await proposal().catch(e => note(e.message, true)); });

async function showView(v) {
  if (!JC.doc || !JC.doc.views[v].ready) { JC.view = v; buttons(); draw(); waitLine(); return; }
  JC.view = v; JC.hover = null; buttons();
  if (!JC.J[v]) { JC.J[v] = clone(base(v)); JC.good[v] = clone(JC.J[v]); await preview(v, true); }
  else { draw(); side(); }
  waitLine();
}

// ------------------------------------------------------------------ previews (one at a time per view, latest wins)
/** Re-cut view v with its current joints. A request while one runs is remembered once and sent after it. */
async function preview(v, first = false) {
  if (JC.run[v]) { JC.again[v] = true; busy(); return; }
  JC.run[v] = true; JC.again[v] = false; busy(); const sent = clone(JC.J[v]), build = JC.build;
  try {
    const r = await get("character.cut_preview", { build, view: v, joints: first ? undefined : sent });   // first: saved, else the fit
    if (build !== JC.build) return;
    JC.pv[v] = { ...r, img: await loadImg(r.overlay) }; JC.good[v] = clone(sent);
    if (first) { JC.J[v] = clone(r.joints); JC.good[v] = clone(r.joints); }
    note("");
  } catch (e) {   // a refused move: say why and put the joints back where the last good preview had them
    if (build !== JC.build) return;
    const back = JC.good[v], u = JC.undo[v];
    while (u.length && !same(JSON.parse(u[u.length - 1]), back)) u.pop();
    if (u.length) u.pop();
    JC.J[v] = clone(back); JC.again[v] = false; note(e.message.replace(/^\w+Error\((['"])(.*)\1\)$/s, "$2"), true);   // ValueError('...') -> its text
  } finally {
    if (build === JC.build) { JC.run[v] = false; if (JC.again[v]) preview(v); }
    busy(); if (v === JC.view) { draw(); side(); } buttons();
  }
}
function busy() {   // the picture is stale while a re-cut runs
  const v = JC.view, on = !!JC.run[v];
  $("jcBusy").hidden = !on; $("jcBusy").textContent = JC.again[v] ? "re-cutting … one more after this (latest joints)" : "re-cutting … the picture shows the last cut";
  $("jcPosed").classList.toggle("stale", on); $("jcCv").classList.toggle("stale", on);
}
function note(m, bad = false) { JC.note = m; $("jcMsg").innerHTML = m ? `<span style="color:${bad ? "var(--bad)" : "var(--ok)"}">${esc(m)}</span>` : ""; }

// ------------------------------------------------------------------ the side column and buttons
function side() {
  const v = JC.view, r = JC.pv[v], J = JC.J[v]; if (!J) { $("jcList").innerHTML = ""; $("jcInfo").textContent = ""; return; }
  if (r) $("jcPosed").src = r.posed;
  const mv = movedOf(J, JC.fit[v]), d = JC.doc.views[v], miss = (r && r.joint_miss) || {};
  $("jcInfo").innerHTML = `${v}: ${mv.length ? `${mv.length} joint${mv.length > 1 ? "s" : ""} moved from the fit` : "as fitted"}`
    + (JC.saved[v] ? ` · saved ${esc(JC.saved[v].saved.replace("T", " "))}${d.saved_on_this ? "" : " (on an older fit)"}` : " · nothing saved")
    + (dirty(v) ? ` · <span style="color:var(--warn)">unsaved moves</span>` : "")
    + (r ? ` · rebuilt error ${r.rebuilt_error}` : "") + (d.others && d.others.length ? ` · joints also saved for ${d.others.length} other figure${d.others.length > 1 ? "s" : ""}` : "");
  $("jcList").innerHTML = `<div class="jcrow jchead"><span>joint</span><span title="canvas px between the joint and the border its two parts share">off the border</span></div>`
    + names(J).map(n => { const m = miss[n], round = n.endsWith(".pivot");   // shoulders and hips: a disc's rim
      const val = round ? `<span class="hint" title="a round joint: its border isn't a line">round</span>` : m == null ? "–" : `${m} px`;
      return `<div class="jcrow ${mv.includes(n) ? "mv" : ""} ${JC.hover === n ? "on" : ""}" data-jcn="${n}"><span>${esc(label(v, n))}</span><span ${!round && m > 6 ? `style="color:var(--warn)"` : ""}>${val}</span></div>`; }).join("");
  $("jcList").querySelectorAll("[data-jcn]").forEach(r => { r.onmouseenter = () => { JC.hover = r.dataset.jcn; draw(); }; r.onmouseleave = () => { JC.hover = null; draw(); }; });
}
function buttons() {
  const v = JC.view, has = !!JC.J[v];
  document.querySelectorAll("[data-jcview]").forEach(b => { const w = b.dataset.jcview;
    b.classList.toggle("on", w === v); b.textContent = `${w}${JC.doc && !JC.doc.views[w].ready ? " (fitting)" : dirty(w) ? " •" : ""}`;
    b.title = JC.doc && !JC.doc.views[w].ready ? "not fitted yet" : dirty(w) ? "unsaved moves" : ""; });
  $("jcUndo").disabled = !has || !JC.undo[v].length; $("jcReset").disabled = !has || same(JC.J[v], JC.fit[v]);
  $("jcSave").disabled = !has || !!JC.run[v]; $("jcSave").classList.toggle("unsaved", has && dirty(v)); $("jcClear").disabled = !JC.saved[v];
}

// ------------------------------------------------------------------ the canvas: overlay, bones, handles
function size() {   // a square that fills the stage's height (or width); canvas pixels follow the device's
  const st = $("jcStage"), cv = $("jcCv"), css = Math.max(200, Math.floor(Math.min(st.clientHeight, st.clientWidth))), dpr = window.devicePixelRatio || 1;
  cv.style.width = cv.style.height = css + "px"; const px = Math.round(css * dpr); if (cv.width !== px) { cv.width = px; cv.height = px; }
}
function draw() {
  const cv = $("jcCv"), x = cv.getContext("2d"), v = JC.view, J = JC.J[v], F = JC.fit[v], r = JC.pv[v], vw = JC.vw, k = cv.width / RIG, z = vw.z;
  x.setTransform(1, 0, 0, 1, 0, 0); x.fillStyle = "#c4c6cc"; x.fillRect(0, 0, cv.width, cv.height);
  if (!J) return;
  x.setTransform(k * z, 0, 0, k * z, k * vw.ox, k * vw.oy);
  if (r && r.img) { x.imageSmoothingEnabled = z < 3; x.drawImage(r.img, 0, 0, RIG, RIG); }
  const px = 1 / z, mv = new Set(movedOf(J, F));   // px: one screen pixel in rig units, so handles keep their size
  x.lineWidth = 1.6 * px; x.strokeStyle = JCC.bone;
  for (const kk of Object.keys(J).filter(n => !BODY.includes(n))) { x.beginPath(); LIMB.forEach((j, i) => i ? x.lineTo(...J[kk][j]) : x.moveTo(...J[kk][j])); x.stroke(); }
  x.beginPath(); x.moveTo(...J.neck); x.lineTo(...J.pelvis); x.lineTo(...J.crotch); x.stroke();
  for (const n of mv) { const a = pt(F, n), b = pt(J, n);   // where the fit had it: a faint ring and a dashed line
    x.strokeStyle = JCC.ghost; x.lineWidth = px; x.setLineDash([3 * px, 3 * px]); x.beginPath(); x.moveTo(...a); x.lineTo(...b); x.stroke(); x.setLineDash([]);
    x.beginPath(); x.arc(a[0], a[1], 4 * px, 0, 7); x.stroke(); }
  for (const n of names(J)) { const p = pt(J, n), on = n === JC.hover || (JC.drag && JC.drag.name === n), rr = (on ? 6.5 : 5) * px;
    x.fillStyle = mv.has(n) ? JCC.moved : BODY.includes(n) ? JCC.body : JCC.fit;
    x.beginPath(); x.arc(p[0], p[1], rr, 0, 7); x.fill(); x.strokeStyle = "#000"; x.lineWidth = (on ? 2 : 1) * px; x.stroke(); }
  x.setTransform(1, 0, 0, 1, 0, 0);
  const dpr = window.devicePixelRatio || 1, toScr = (p) => [k * (p[0] * z + vw.ox), k * (p[1] * z + vw.oy)];
  const hv = (JC.drag && JC.drag.name) || JC.hover;
  if (hv) {   // the hovered joint's name in plain words, beside it
    const s = toScr(pt(J, hv)), t = label(v, hv); x.font = `${12 * dpr}px system-ui`;
    const w = x.measureText(t).width + 10 * dpr, bx = Math.min(cv.width - w - 4, s[0] + 10 * dpr), by = Math.max(4, s[1] - 26 * dpr);
    x.fillStyle = "rgba(0,0,0,.75)"; x.fillRect(bx, by, w, 18 * dpr); x.fillStyle = "#fff"; x.fillText(t, bx + 5 * dpr, by + 13 * dpr);
  }
  if (z > 1.01) { x.fillStyle = "rgba(0,0,0,.55)"; x.fillRect(6, 6, 46 * dpr, 20 * dpr); x.fillStyle = "#fff"; x.font = `${12 * dpr}px system-ui`; x.fillText(`${z.toFixed(1)}×`, 12, 21 * dpr); }
}
function zoomBy(f, s) { zoomAt(JC.vw, s || [RIG / 2, RIG / 2], f); draw(); }
function hit(p) {   // the nearest handle within 10 screen px
  const J = JC.J[JC.view]; if (!J) return null; let best = null, bd = 10 / JC.vw.z;
  for (const n of names(J)) { const q = pt(J, n), d = Math.hypot(q[0] - p[0], q[1] - p[1]); if (d < bd) { bd = d; best = n; } }
  return best;
}
function wire() {   // pointer events, so a pen works like the mouse
  const cv = $("jcCv");
  const scr = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * RIG / r.width, (e.clientY - r.top) * RIG / r.height]; };
  const pos = e => { const s = scr(e), vw = JC.vw; return [(s[0] - vw.ox) / vw.z, (s[1] - vw.oy) / vw.z]; };
  cv.oncontextmenu = e => e.preventDefault();
  cv.onwheel = e => { e.preventDefault(); zoomBy(wheelFactor(e), scr(e)); };
  cv.onpointerdown = e => {
    const v = JC.view; if (!JC.J[v]) return; e.preventDefault(); cv.setPointerCapture(e.pointerId);
    const n = e.button === 0 ? hit(pos(e)) : null;
    if (!n) { JC.pan = { s: scr(e), ox: JC.vw.ox, oy: JC.vw.oy }; cv.style.cursor = "grabbing"; return; }
    JC.drag = { v, name: n, before: JSON.stringify(JC.J[v]), from: pos(e), at: pt(JC.J[v], n).slice(), moved: false }; draw();
  };
  cv.onpointermove = e => {
    if (JC.pan) { const s = scr(e); JC.vw.ox = JC.pan.ox + s[0] - JC.pan.s[0]; JC.vw.oy = JC.pan.oy + s[1] - JC.pan.s[1]; draw(); return; }
    const d = JC.drag;
    if (!d) { const h = hit(pos(e)); cv.style.cursor = h ? "pointer" : "grab"; if (h !== JC.hover) { JC.hover = h; draw(); side(); } return; }
    const p = pos(e), q = [d.at[0] + p[0] - d.from[0], d.at[1] + p[1] - d.from[1]].map(c => Math.round(Math.min(RIG, Math.max(0, c)) * 10) / 10);
    setPt(JC.J[d.v], d.name, q); d.moved = true; draw();
  };
  cv.onpointerup = cv.onpointercancel = () => {
    if (JC.pan) { JC.pan = null; cv.style.cursor = "grab"; return; }
    const d = JC.drag; JC.drag = null; if (!d) return;
    if (d.moved) { JC.undo[d.v].push(d.before); if (JC.undo[d.v].length > 80) JC.undo[d.v].shift(); note(""); preview(d.v); }
    draw(); side(); buttons();
  };
  window.addEventListener("keydown", e => {
    if (!isOpen() || ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") { e.preventDefault(); guard(undo)(); }
    else if (e.key === "+" || e.key === "=") zoomBy(1.4);
    else if (e.key === "-") zoomBy(1 / 1.4);
    else if (e.key === "0") { Object.assign(JC.vw, { z: 1, ox: 0, oy: 0 }); draw(); }
    else if (e.key === "Escape") close(false);
  });
}

// ------------------------------------------------------------------ undo, reset, save, clear, close
function undo() {
  const v = JC.view, u = JC.undo[v]; if (!u.length) return;
  JC.J[v] = JSON.parse(u.pop()); note(""); draw(); side(); buttons(); preview(v);
}
function resetFit() {
  const v = JC.view; if (!JC.J[v] || same(JC.J[v], JC.fit[v])) return;
  JC.undo[v].push(JSON.stringify(JC.J[v])); JC.J[v] = clone(JC.fit[v]); note(""); draw(); side(); buttons(); preview(v);
}
async function save() {
  const v = JC.view; if (!JC.J[v]) return;
  const e = await post("character.save_cut_joints", { build: JC.build, view: v, joints: JC.J[v] });
  JC.saved[v] = e; JC.doc.views[v].saved = e; JC.doc.views[v].saved_on_this = true; keepState(JC.doc);
  note(`${v} saved, the cut will use these (${e.moved.length} joint${e.moved.length === 1 ? "" : "s"} moved)`); side(); buttons(); refreshRow();
}
async function clearSaved() {
  const v = JC.view; if (!JC.saved[v]) return;
  await post("character.clear_cut_joints", { build: JC.build, view: v });
  JC.saved[v] = null; JC.doc.views[v].saved = null; keepState(JC.doc);
  note(`${v}: saved joints cleared, the cut fits again`); side(); buttons(); refreshRow();
}
function close(force) {
  const open = VIEWS.filter(dirty);
  if (open.length && !force) { $("jcAskWhat").textContent = open.join(" and "); $("jcAsk").hidden = false; return; }
  $("jcAsk").hidden = true; $("jc").hidden = true; document.body.style.overflow = ""; JC.wait = null;
  refreshRow();
}

// <exports>
export { JC, STATE, cutState, keepState, openJoints };
// </exports>
