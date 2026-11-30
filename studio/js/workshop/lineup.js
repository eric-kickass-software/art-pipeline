// Character Workshop, Lineup tab: every race x male / female x front / back figure side by side, at each race's
// height on one ground line, so the style and the body shapes of the whole cast are judged (and approved) together
// before anything is cut into a puppet. Figures are the Race tab's male / female candidates (op character.lineup).
// The Look select shows the cast in one look (art style, races.json `looks`) and sets the look new fronts are made in.
// A "hair" badge marks a figure the figure check found hair on (cell `checks`, tooltip = what was found); a front cell's
// `pair` note says when its approved front has hair and its approved back doesn't. "Clean" on a flagged front queues a
// bald twin of it (op character.clean_figure), which arrives as a new candidate; cell `twins` {twin: original}.
// "Turn legs" on an approved front whose back is approved queues op character.turn_legs (new front and back candidates
// with the legs turned to the view); a "legs" tag marks those twins (cell `legs` {twin: original}).
import { get, post } from "../api.js";
// <imports>
import { $, esc, guard, img, jobs, queue } from "./common.js";
import { RC } from "./races.js";
// </imports>
const LU = { st: null, inited: false, shown: {}, busy: false, look: "*" };   // shown: the candidate on display per cell key
const ALL = "*";                                                  // LU.look: every look ("" = the Race tab's wording)
const lookName = (id) => id ? (LU.st.looks.find(l => l.id === id) || { name: id }).name : "Race tab wording";
/** A cell's candidates in the picked look. A back has no look of its own: it shows when its approved front has the look. */
function shownCands(r, sex, facing) {
  const c = r.cells[`${sex}.${facing}`], fc = r.cells[`${sex}.front`];
  if (LU.look === ALL) return c.candidates;
  if (facing === "front") return c.candidates.filter(f => (c.looks[f] || "") === LU.look);
  return fc.approved && (fc.looks[fc.approved] || "") === LU.look ? c.candidates : [];
}
const STAGE = { w: 230, h: 300, base: 236, floor: 10 };           // px; base = a height-1 figure's height on the stage
const SEXSIGN = { male: "♂", female: "♀" };
const cellKey = (race, sex, facing) => `${race}.${sex}.${facing}`;

async function initLineup() {
  if (!LU.inited) {
    LU.inited = true;
    $("luFronts").onclick = guard(() => queueMissing("front"));
    $("luBacks").onclick = guard(() => queueMissing("back"));
    $("luLook").onchange = () => { LU.look = $("luLook").value; renderLineup(); };
  }
  await loadLineup();
}
async function loadLineup() {
  LU.st = await get("character.lineup");
  const ids = [ALL, "", ...LU.st.looks.map(l => l.id)];
  if (!ids.includes(LU.look)) LU.look = ALL;
  $("luLook").innerHTML = ids.map(id => `<option value="${esc(id)}" ${id === LU.look ? "selected" : ""}>${id === ALL ? "All looks" : esc(lookName(id))}</option>`).join("");
  renderLineup();
}
/** Queue figures for every cell of one facing that has no candidate yet (backs: only where the front is approved). */
async function queueMissing(facing) {
  const n = +$("luN").value, seed = +$("luSeed").value, list = [];
  const want = facing === "back" ? [null] : LU.look === ALL ? ["", ...LU.st.looks.map(l => l.id)] : [LU.look];
  for (const look of want) for (const r of LU.st.races) for (const sex of LU.st.sexes) {
    const c = r.cells[`${sex}.${facing}`];
    const have = look === null ? c.candidates.length : c.candidates.some(f => (c.looks[f] || "") === look);
    if (c.ready === true && !have)
      list.push({ kind: "race", race: r.race, sex, facing, n, seed, look: look || "", label: `${r.race} · ${sex} · ${facing}${look ? " · " + look : ""}` });
  }
  if (!list.length) { $("luStatus").textContent = facing === "back" ? " no approved front is missing a back" : " every front has candidates in this look"; return; }
  await queue(list); $("luStatus").textContent = ` queued ${list.length} job${list.length > 1 ? "s" : ""}`;
}
function figureHtml(r, c, file) {   // one figure at the race's height, its feet on the stage's ground line
  const [x0, y0, x1, y1, w, h] = c.boxes[file], k = STAGE.base * r.height / Math.max(1, y1 - y0);
  const left = STAGE.w / 2 - (x0 + x1) / 2 * k, top = STAGE.h - STAGE.floor - y1 * k;
  return `<img loading="lazy" src="${img(file)}" style="position:absolute;left:${left.toFixed(1)}px;top:${top.toFixed(1)}px;width:${(w * k).toFixed(1)}px;height:${(h * k).toFixed(1)}px">`;
}
function cellHtml(r, sex, facing) {
  const c = r.cells[`${sex}.${facing}`], key = cellKey(r.race, sex, facing), list = shownCands(r, sex, facing), n = list.length;
  let file = LU.shown[key];
  if (!list.includes(file)) file = list.includes(c.approved) ? c.approved : list[0];
  LU.shown[key] = file;
  const i = list.indexOf(file), on = file && file === c.approved, d = `data-race="${r.race}" data-sex="${sex}" data-f="${facing}"`;
  const chk = file && (c.checks || {})[file];   // the figure check: hair (or other extras) found before the cut
  const badge = chk && chk.flag ? `<b class="lubadge" title="${esc("Figure check: " + chk.note + ". The cut fits the rig without it, but it stays in the art: pick or make a figure without it.")}">hair</b>` : "";
  const stage = `<div class="lustage ${on ? "on" : ""}" style="width:${STAGE.w}px;height:${STAGE.h}px">${file ? figureHtml(r, c, file)
    : `<div class="hint" style="padding:12px">${c.ready === true ? (c.candidates.length ? "none in this look yet" : "no candidates yet") : esc(c.ready)}</div>`}${badge}<i></i></div>`;
  const pair = c.pair ? `<div class="hint lupair">${esc(c.pair)}</div>` : "";
  const tag = file && facing === "front" ? `<div class="hint" style="text-align:center;margin-top:3px">${esc(lookName(c.looks[file] || ""))}</div>` : "";
  const nav = n ? `<div class="row" style="gap:4px;margin:4px 0 0;justify-content:center">
      <button data-lunav="-1" ${d} ${n > 1 ? "" : "disabled"} title="Previous candidate">◀</button><span class="hint">${i + 1} / ${n}</span>
      <button data-lunav="1" ${d} ${n > 1 ? "" : "disabled"} title="Next candidate">▶</button>
      <button data-luapp ${d} style="flex:1">${on ? "✓ approved" : "Approve"}</button>
      ${on ? "" : `<button data-luarc ${d} title="Archive this candidate (moves to archive/workshop/)">✕</button>`}</div>` : "";
  const more = c.ready === true ? `<button data-lumore ${d} title="Queue more candidates for this cell">＋ more</button>` : "";
  const twin = Object.keys(c.twins || {}).some(t => c.twins[t] === file);   // a bald twin of this figure exists already
  const clean = chk && chk.flag && facing === "front" ? `<button data-luclean ${d} title="${esc("Queue a bald twin of this figure (a FLUX edit: the hair off, nothing else changed) as a new candidate; this one stays." + (twin ? " It has a twin already." : ""))}">Clean${twin ? " again" : ""}</button>` : "";
  // Turn legs: on the approved front of a pair whose back is approved too (op character.turn_legs, job race_legs)
  const bc = r.cells[`${sex}.back`], hasLegs = Object.values(c.legs || {}).includes(file);
  const legs = facing === "front" && on && bc.approved ? `<button data-lulegs ${d} title="${esc("Turn the legs to the view (knees and feet pointing down-left, each leg keeping its length): makes new fronts and new backs from this approved pair, as new candidates; nothing is replaced. Run it before the joint check." + (hasLegs ? " This figure has legs twins already." : ""))}">Turn legs</button>` : "";
  const legsOf = file && (c.legs || {})[file];   // this candidate is a legs twin
  const ltag = legsOf ? `<b class="lubadge lulegs" title="${esc("Legs turned, made from " + legsOf.split("/").pop() + ". Approve it, then its back" + (facing === "front" ? " (the approved back stays approved; saved joints carry over)." : "."))}">legs</b>` : "";
  return `<td><div class="lucell">${stage.replace("<i></i></div>", `${ltag}<i></i></div>`)}${tag}${pair}${nav}<div class="row" style="gap:4px;margin:4px 0 0;justify-content:center">${more}${clean}${legs}</div></div></td>`;
}
function renderLineup() {
  const a = document.activeElement;
  if ($("luGrid").contains(a) && a.tagName === "INPUT") return;   // a height being typed
  const st = LU.st; if (!st) return;
  const cols = st.sexes.flatMap(sex => st.facings.map(f => [sex, f]));
  $("luGrid").innerHTML = `<table class="lutable"><tr><th></th>${cols.map(([s, f]) => `<th>${SEXSIGN[s] || s} ${s} · ${f}</th>`).join("")}</tr>
    ${st.races.map(r => `<tr><th style="text-align:left;vertical-align:top"><div><b>${esc(r.name)}</b></div>
      <div class="row" style="gap:4px;margin:6px 0"><label title="The race's height: 1 = the Template figure's height. Sets how tall its figures stand here and how big its puppet is cut.">Height</label>
        <input data-luh="${r.race}" type="number" step="0.05" min="0.4" max="1.3" value="${r.height}" style="max-width:70px"></div>
      <button data-lurace="${r.race}">Race tab →</button></th>
      ${cols.map(([s, f]) => cellHtml(r, s, f)).join("")}</tr>`).join("")}</table>`;
  const cell = (b) => { const r = st.races.find(x => x.race === b.dataset.race);
    return { r, sex: b.dataset.sex, facing: b.dataset.f, key: cellKey(b.dataset.race, b.dataset.sex, b.dataset.f), c: r.cells[`${b.dataset.sex}.${b.dataset.f}`] }; };
  document.querySelectorAll("[data-lunav]").forEach(b => b.onclick = () => {
    const { r, sex, key, facing } = cell(b), list = shownCands(r, sex, facing), n = list.length;
    LU.shown[key] = list[(list.indexOf(LU.shown[key]) + +b.dataset.lunav + n) % n]; renderLineup(); });
  document.querySelectorAll("[data-luapp]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, facing, key } = cell(b);
    await post("character.approve_mannequin", { build: `${r.race}.${sex}`, facing, file: LU.shown[key] }); await loadLineup(); }));
  document.querySelectorAll("[data-luarc]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, facing, key } = cell(b);
    await post("character.archive_mannequin", { build: `${r.race}.${sex}`, facing, file: LU.shown[key] }); delete LU.shown[key]; await loadLineup(); }));
  document.querySelectorAll("[data-lumore]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, facing, c, key } = cell(b), n = +$("luN").value;   // more in the picked look (All looks: the shown figure's)
    const look = facing !== "front" ? "" : LU.look === ALL ? (c.looks[LU.shown[key]] || "") : LU.look;
    await queue([{ kind: "race", race: r.race, sex, facing, n, seed: +$("luSeed").value + c.candidates.length, look,
      label: `${r.race} · ${sex} · ${facing}${look ? " · " + look : ""}` }]); }));
  document.querySelectorAll("[data-luclean]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, key } = cell(b);   // the twin shows up as a new candidate when the job is done (the refresh below)
    await post("character.clean_figure", { build: `${r.race}.${sex}`, file: LU.shown[key] });
    $("luStatus").textContent = ` queued a bald twin of ${r.race} · ${sex} · front`; LU.busy = true; }));
  document.querySelectorAll("[data-lulegs]").forEach(b => b.onclick = guard(async () => {
    const { r, sex } = cell(b);   // the twins arrive as new candidates; the job's message says what was made
    const { job } = await post("character.turn_legs", { build: `${r.race}.${sex}` });
    LU.legsJob = job; $("luStatus").textContent = ` turning the legs of ${r.race} · ${sex} (front, then back)…`; LU.busy = true; }));
  document.querySelectorAll("[data-lurace]").forEach(b => b.onclick = () => {
    RC.race = b.dataset.lurace; document.querySelector('.tab[data-t="races"]').click(); });
  document.querySelectorAll("[data-luh]").forEach(inp => inp.onchange = guard(async () => {
    const h = +inp.value; if (!(h >= 0.4 && h <= 1.3)) throw new Error("Height is between 0.4 and 1.3.");
    const doc = (await get("character.race", { race: inp.dataset.luh })).spec;
    doc.races[inp.dataset.luh].height = h;
    await post("character.save_races", { spec: doc }); inp.blur(); await loadLineup(); }));
}
document.querySelector('.tab[data-t="lineup"]').addEventListener("click", guard(initLineup));
setInterval(() => {   // refresh while figure jobs run, and once more when the queue goes idle
  if (!LU.inited || !document.querySelector('.tab[data-t="lineup"]').classList.contains("on")) return;
  const busy = jobs.some(j => j.status === "running" || j.status === "queued");
  const lj = LU.legsJob && jobs.find(j => j.id === LU.legsJob);   // Turn legs: its result's message (or error) when done
  if (lj && ["done", "failed", "cancelled"].includes(lj.status)) {
    $("luStatus").textContent = " " + (lj.status === "done" ? ((lj.result || {}).message || "legs turned") : `turn legs ${lj.status}${lj.error ? ": " + lj.error : ""}`);
    LU.legsJob = null;
  }
  if (busy || LU.busy) loadLineup().catch(() => {});
  LU.busy = busy;
}, 4000);

// <exports>
export { LU, initLineup, loadLineup, renderLineup };
// </exports>
