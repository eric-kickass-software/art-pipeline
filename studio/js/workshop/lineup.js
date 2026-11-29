// Character Workshop, Lineup tab: every race x male / female x front / back figure side by side, at each race's
// height on one ground line, so the style and the body shapes of the whole cast are judged (and approved) together
// before anything is cut into a puppet. Figures are the Race tab's male / female candidates (op character.lineup).
import { get, post } from "../api.js";
// <imports>
import { $, esc, guard, img, jobs, queue } from "./common.js";
import { RC } from "./races.js";
// </imports>
const LU = { st: null, inited: false, shown: {}, busy: false };   // shown: the candidate on display per cell key
const STAGE = { w: 230, h: 300, base: 236, floor: 10 };           // px; base = a height-1 figure's height on the stage
const SEXSIGN = { male: "♂", female: "♀" };
const cellKey = (race, sex, facing) => `${race}.${sex}.${facing}`;

async function initLineup() {
  if (!LU.inited) {
    LU.inited = true;
    $("luFronts").onclick = guard(() => queueMissing("front"));
    $("luBacks").onclick = guard(() => queueMissing("back"));
  }
  await loadLineup();
}
async function loadLineup() {
  LU.st = await get("character.lineup");
  renderLineup();
}
/** Queue figures for every cell of one facing that has no candidate yet (backs: only where the front is approved). */
async function queueMissing(facing) {
  const n = +$("luN").value, seed = +$("luSeed").value, list = [];
  for (const r of LU.st.races) for (const sex of LU.st.sexes) {
    const c = r.cells[`${sex}.${facing}`];
    if (c.ready === true && !c.candidates.length)
      list.push({ kind: "race", race: r.race, sex, facing, n, seed, label: `${r.race} · ${sex} · ${facing}` });
  }
  if (!list.length) { $("luStatus").textContent = facing === "back" ? " no approved front is missing a back" : " every front has candidates"; return; }
  await queue(list); $("luStatus").textContent = ` queued ${list.length} job${list.length > 1 ? "s" : ""}`;
}
function figureHtml(r, c, file) {   // one figure at the race's height, its feet on the stage's ground line
  const [x0, y0, x1, y1, w, h] = c.boxes[file], k = STAGE.base * r.height / Math.max(1, y1 - y0);
  const left = STAGE.w / 2 - (x0 + x1) / 2 * k, top = STAGE.h - STAGE.floor - y1 * k;
  return `<img loading="lazy" src="${img(file)}" style="position:absolute;left:${left.toFixed(1)}px;top:${top.toFixed(1)}px;width:${(w * k).toFixed(1)}px;height:${(h * k).toFixed(1)}px">`;
}
function cellHtml(r, sex, facing) {
  const c = r.cells[`${sex}.${facing}`], key = cellKey(r.race, sex, facing), n = c.candidates.length;
  let file = LU.shown[key];
  if (!c.candidates.includes(file)) file = c.candidates.includes(c.approved) ? c.approved : c.candidates[0];
  LU.shown[key] = file;
  const i = c.candidates.indexOf(file), on = file && file === c.approved, d = `data-race="${r.race}" data-sex="${sex}" data-f="${facing}"`;
  const stage = `<div class="lustage ${on ? "on" : ""}" style="width:${STAGE.w}px;height:${STAGE.h}px">${file ? figureHtml(r, c, file)
    : `<div class="hint" style="padding:12px">${c.ready === true ? "no candidates yet" : esc(c.ready)}</div>`}<i></i></div>`;
  const nav = n ? `<div class="row" style="gap:4px;margin:4px 0 0;justify-content:center">
      <button data-lunav="-1" ${d} ${n > 1 ? "" : "disabled"} title="Previous candidate">◀</button><span class="hint">${i + 1} / ${n}</span>
      <button data-lunav="1" ${d} ${n > 1 ? "" : "disabled"} title="Next candidate">▶</button>
      <button data-luapp ${d} style="flex:1">${on ? "✓ approved" : "Approve"}</button>
      ${on ? "" : `<button data-luarc ${d} title="Archive this candidate (moves to archive/workshop/)">✕</button>`}</div>` : "";
  const more = c.ready === true ? `<button data-lumore ${d} title="Queue more candidates for this cell">＋ more</button>` : "";
  return `<td><div class="lucell">${stage}${nav}<div class="row" style="gap:4px;margin:4px 0 0;justify-content:center">${more}</div></div></td>`;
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
    const { c, key } = cell(b), n = c.candidates.length;
    LU.shown[key] = c.candidates[(c.candidates.indexOf(LU.shown[key]) + +b.dataset.lunav + n) % n]; renderLineup(); });
  document.querySelectorAll("[data-luapp]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, facing, key } = cell(b);
    await post("character.approve_mannequin", { build: `${r.race}.${sex}`, facing, file: LU.shown[key] }); await loadLineup(); }));
  document.querySelectorAll("[data-luarc]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, facing, key } = cell(b);
    await post("character.archive_mannequin", { build: `${r.race}.${sex}`, facing, file: LU.shown[key] }); delete LU.shown[key]; await loadLineup(); }));
  document.querySelectorAll("[data-lumore]").forEach(b => b.onclick = guard(async () => {
    const { r, sex, facing, c } = cell(b), n = +$("luN").value;
    await queue([{ kind: "race", race: r.race, sex, facing, n, seed: +$("luSeed").value + c.candidates.length, label: `${r.race} · ${sex} · ${facing}` }]); }));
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
  if (busy || LU.busy) loadLineup().catch(() => {});
  LU.busy = busy;
}, 4000);

// <exports>
export { LU, initLineup, loadLineup, renderLineup };
// </exports>
