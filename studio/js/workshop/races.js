// Character Workshop, Race tab: the race's text and, per gender, its figure (front + back), the cut into a puppet and
// the build's puppets (specs/races.json; the clothes and the cut's hidden-ends wording are in specs/paint.json).
// the style groups (specs/ai_style.json) in prompt order; the Race tab picks which of them a race prompt uses
import { get, post, url } from "../api.js";
import { stripHtml } from "../ramp-chips.js";
// <imports>
import { $, esc, guard, img, jobs, openInEditor, queue } from "./common.js";
import { cutState, keepState, openJoints } from "./joints.js";
// </imports>
const ORDER = ["medium", "style", "proportions", "view", "rendering", "framing", "world"];
const SEXES = { male: "Male", female: "Female" };   // the builds a figure is made and cut for
// ------------------------------------------------------------------ races
const RC = { race: null, st: null, inited: false };
const chips = (el, on) => { if (!$(el).contains(document.activeElement))
  $(el).innerHTML = ORDER.map(g => `<label class="chip"><input type="checkbox" data-g="${g}" style="width:auto" ${on.has(g)?"checked":""}> ${g}</label>`).join(""); };
const checked = el => [...document.querySelectorAll(`#${el} input:checked`)].map(i => i.dataset.g);
async function initRaces() {
  if (!RC.inited) {
    RC.inited = true;
    $("raceSel").onchange = guard(async () => { RC.race = $("raceSel").value; await loadRace(); });
    $("raceSave").onclick = guard(saveRaceSpec);
    $("raceNew").onclick = guard(async () => {
      const id = (prompt("New race id (lowercase, e.g. dwarf):") || "").trim(); if (!id) return;
      const doc = RC.st.spec; if (doc.races[id]) throw new Error(`${id} already exists.`);
      doc.races[id] = { name: id[0].toUpperCase() + id.slice(1), traits: id };
      await post("character.save_races", { spec: doc }); RC.race = id; await loadRace(); });
    $("raceRamps").onclick = () => document.querySelector('.tab[data-t="ramps"]').click();
    $("ppSave").onclick = guard(async () => {   // the cut's wording; the older Paint route's fields go back as loaded
      const sp = JSON.parse(JSON.stringify(RC.pspec.spec));
      sp.complete = { front: $("ppCmpFront").value.trim(), back: $("ppCmpBack").value.trim() };
      sp.blank = $("ppBlank").value.trim(); sp.style_groups = checked("ppGroups");
      await post("character.save_paint_spec", { spec: sp }); $("ppStatus").textContent = " saved"; await loadRace(); });
    $("rpSave").onclick = guard(async () => {
      const doc = RC.st.spec;
      doc.pose = $("rpPose").value.trim(); doc.base_body = $("rpBody").value.trim(); doc.style_groups = checked("rpGroups");
      await post("character.save_races", { spec: doc }); $("rpStatus").textContent = " saved"; await loadRace(); });
  }
  await loadRace();
}
function fillSharedPrompts() {
  const doc = RC.st.spec, keep = id => document.activeElement === $(id), set = (id, v) => { if (!keep(id)) $(id).value = v || ""; };
  set("rpPose", doc.pose); set("rpBody", doc.base_body); chips("rpGroups", new Set(doc.style_groups || []));
  const ps = (RC.pspec || {}).spec;
  if (ps) { set("ppCmpFront", ps.complete.front); set("ppCmpBack", ps.complete.back); set("ppBlank", ps.blank);
    chips("ppGroups", new Set(ps.style_groups || [])); }
}
async function loadRace() {
  const first = await get("character.race", { race: RC.race || "human" });
  RC.race = first.race; RC.st = first;
  RC.paint = {};   // each build's puppets (cut from the figure, or painted by the older route), per sex
  await Promise.all([get("character.paint_spec").then(ps => { RC.pspec = ps; }, () => { RC.pspec = null; }),
    ...Object.keys(SEXES).map(async sex => {
      try { RC.paint[sex] = await get("character.paint_state", { build: `${RC.race}.${sex}` }); } catch (e) { RC.paint[sex] = null; }
      const b = (RC.st.builds || {})[sex];   // the Cut row's joints line: fitted / nudged, read without starting a fit
      if (b && b.front.approved && b.back.approved)
        try { keepState(await get("character.cut_joints", { build: `${RC.race}.${sex}` })); } catch (e) { } })]);
  const doc = RC.st.spec;
  $("raceSel").innerHTML = Object.entries(doc.races).map(([id, r]) => `<option value="${id}" ${id===RC.race?"selected":""}>${r.name} (${id})</option>`).join("");
  const r = doc.races[RC.race];
  if (document.activeElement !== $("raceTraits")) $("raceTraits").value = r.traits || "";
  if (document.activeElement !== $("raceDesc")) $("raceDesc").value = r.description || "";
  if (document.activeElement !== $("raceHeight")) $("raceHeight").value = r.height ?? 1;
  $("raceFrom").innerHTML = `<option value="">(generated)</option>` + Object.keys(doc.races).filter(x => x !== RC.race)
    .map(x => `<option ${x===r.from?"selected":""}>${x}</option>`).join("");
  if (document.activeElement !== $("raceFromEdit")) $("raceFromEdit").value = r.from_edit || "";
  $("raceFromRow").style.display = r.from ? "" : "none";
  $("raceFrom").onchange = () => { $("raceFromRow").style.display = $("raceFrom").value ? "" : "none"; };
  const ramps = Object.entries(RC.st.ramps);
  $("raceRampList").innerHTML = ramps.length ? ramps.map(([n, e]) => `<span class="ritem" title="${n}"><span class="nm">${n}</span>${stripHtml(e.colors)}</span>`).join("")
    : `<span class="hint">No skin ramps tagged "${RC.race}" yet: tag them in the Ramps tab (Races field).</span>`;
  fillSharedPrompts(); renderRaceGrid();
}
const RCD = {};   // unsaved prompt text in the race grid (survives the periodic refresh), by data-draft key
const draft = (key, saved) => (key in RCD ? RCD[key] : (saved || ""));
const unsaved = (sex, keys = ["sex", "pcl", "pex"]) => keys.some(k => RCD[`${k}:${sex}`] !== undefined);
const paintSex = sex => (((RC.pspec || {}).spec || {}).sexes || {})[sex] || {};   // its clothes and cut words (specs/paint.json)
function promptField(key, label, saved, rows = 2, hint = "") {
  return `<div class="row" style="margin:4px 0"><label style="min-width:120px">${label}</label>
    <textarea data-draft="${key}" rows="${rows}" style="flex:1">${esc(draft(key, saved))}</textarea></div>${hint ? `<div class="hint">${hint}</div>` : ""}`;
}
function progressCard(pr, arcAttrs) {   // a candidate still being made (or failed): its progress instead of its images
  const failed = pr.stage === "failed", pct = failed ? 100 : Math.max(4, Math.round((pr.step - 0.5) / pr.of * 100));
  const mins = Math.floor((Date.now() / 1000 - (pr.at || 0)) / 60), stalled = !failed && mins >= 10;   // a job that died mid-way
  const msg = failed ? `<span style="color:var(--bad)">seed ${pr.seed} failed: ${esc(pr.error || "")}</span>`
    : `⏳ seed ${pr.seed}: step ${pr.step} of ${pr.of}, ${esc(pr.stage)}${mins >= 2 ? ` <span class="hint">(${mins} min on this step${stalled ? ": stalled? a busy GPU slows FLUX down; a Studio restart stops it" : ""})</span>` : ""}`;
  return `<div class="pcand"><div class="pwork"><div>${msg}</div>
    <div class="pbar"><i style="width:${pct}%;${failed ? "background:var(--bad)" : ""}"></i></div></div>
    ${failed || stalled ? `<div class="row" style="margin:0"><button ${arcAttrs} title="Archive it" style="width:auto;padding:2px 8px">✕ archive</button></div>` : ""}</div>`;
}
function fitWarn(fit) {   // parts whose rig fit scored low: check their joints and cut lines
  const bad = Object.entries(fit || {}).flatMap(([v, f]) => Object.entries(f).filter(([, s]) => s < 0.8).map(([n, s]) => `${v} ${n} ${s}`));
  return bad.length ? ` · <span style="color:var(--warn)" title="${bad.join(", ")}">${bad.length} part${bad.length > 1 ? "s" : ""} fitted poorly</span>` : "";
}
function figures(sex) {   // the figure front and back: candidates, approval and their generation
  const b = RC.st.builds[sex]; if (!b) return "";
  return `<div class="grid2">${["front", "back"].map(f => {
    const d = b[f];
    const cands = d.candidates.map(c => `<div class="cand ${c===d.approved?"on":""}"><a href="${img(c)}" target="_blank" title="Open full size"><img loading="lazy" src="${img(c)}" style="image-rendering:auto"></a>
      ${d.stale[c] ? `<div class="hint" style="color:var(--warn)">made from an older source</div>` : ""}
      <div class="row" style="gap:4px;margin:0"><button data-rap="${c}" data-sex="${sex}" data-f="${f}" style="flex:1">${c===d.approved?"✓ approved":"Approve"}</button>
      ${c===d.approved ? "" : `<button data-rdel="${c}" data-sex="${sex}" data-f="${f}" title="Archive (moves to archive/workshop/)" style="width:auto;padding:2px 8px">✕</button>`}</div></div>`).join("");
    return `<div><div class="row"><b>Figure ${f}</b>
      ${d.ready === true ? `<button class="primary" data-rgen="${sex}" data-f="${f}">Queue candidates</button>` : `<span class="hint">${d.ready}</span>`}</div>
      <details><summary class="hint">the prompt this sends (${d.mode === "edit" ? "FLUX edit of the source image" : "text to image"})</summary><div class="prompt">${esc(d.prompt)}</div></details>
      <div class="cands bcands">${cands || `<p class="hint">No candidates yet.</p>`}</div></div>`; }).join("")}</div>`;
}
function cutRow(sex) {   // the cut step: the approved figure pair becomes the puppet's parts as it is
  const b = (RC.st.builds || {})[sex];
  if (!b) return "";
  const ready = b.front.approved && b.back.approved;
  return `<div class="row"><b>Cut</b><span class="hint">the approved figure (front + back) cut into parts where it stands: the rig is fitted
      to it, only the hidden joint ends are painted; ~2 min</span></div>
    ${RC.pspec ? `${promptField(`pex:${sex}`, `Hidden ends (${sex})`, paintSex(sex).extra, 2, `Every race's ${sex}: extra body words for painting the hidden joint ends only (not the figure). The shared wording: Shared prompts, Cut.`)}
      <div class="row"><button data-rowsave="${sex}">Save</button></div>` : ""}
    <div class="row"><label>Seed</label><input data-cutseed="${sex}" type="number" value="1" style="max-width:80px">
      <label class="chip" title="Faces are their own layers (Face tab): the front head is painted blank"><input type="checkbox" data-cutblank="${sex}" style="width:auto" checked> blank face</label>
      ${ready ? `<button class="primary" data-cut="${sex}">Cut the approved figure into a puppet</button>
                 <button data-cutjoints="${sex}" title="See where the fit puts the joints and nudge the ones that are off; the cut uses the saved joints">Check joints</button>`
              : `<span class="hint">Approve this build's figure front and back first.</span>`}</div>
    ${ready ? `<div class="row" style="margin-top:0">${cutState(`${RC.race}.${sex}`)}</div>` : ""}`;
}
function puppetList(sex) {   // the build's puppets: cut from the figure (older painted ones still show and export)
  const p = (RC.paint || {})[sex]; if (!p) return "";
  const cands = p.candidates.slice().reverse().map(c => {
    if (c.progress) return progressCard(c.progress, `data-pparc="${c.id}" data-sex="${sex}"`);
    const u = (f) => `${img(c.dir + "/" + f)}&_t=${c.stamp}`, on = c.id === p.approved;
    const has = (f) => c.files.includes(f);
    return `<div class="pcand ${on ? "on" : ""}">
      <div class="row" style="gap:4px;margin:0;flex-wrap:nowrap">${["rest_front.png", "rest_back.png"].filter(has).map(f => `<a href="${u(f.replace("rest_", "walk_").replace(".png", ".gif"))}" target="_blank" title="click: the walk"><img loading="lazy" src="${u(f)}" style="background:#c4c6cc;border-radius:3px"></a>`).join("")}</div>
      <div class="hint">${["front", "back"].filter(v => has(`rest_${v}.png`)).map(v => `${v}: ${["walk", "flex", "raise"].map(clip => `<a href="${url("character.bend_preview", { build: `${RC.race}.${sex}`, candidate: c.id, view: v, clip, pinned: true }, c.stamp)}" target="_blank" style="color:inherit" title="${{ walk: "The walk", flex: "Elbows and knees bending 0 to 90 degrees", raise: "Arms raised to 120 degrees and a thigh lift" }[clip]}: stiff limbs (left), bending limbs (middle), bending limbs pinned at the shoulders and hips (right)">${clip === "walk" ? "bend" : clip}</a>`).join(" ")}`).join(" · ")}</div>
      <div class="hint">${(c.meta.params || {}).cut ? `cut from the figure · ${["front", "back"].filter(v => has(`cut_${v}.png`)).map(v => `<a href="${u(`cut_${v}.png`)}" target="_blank" style="color:inherit" title="The cut: each part's pixels, the hidden ends (hatched), bones and joints">${v} cut</a>`).join(" · ")} · ` : "painted (older route) · "}seed ${c.meta.seed ?? "?"}${c.edited ? " · hand-edited" : ""}${c.stale ? ` · <span style="color:var(--warn)">painted on an older template</span>` : ""}${fitWarn(c.meta.fit)}</div>
      <div class="row" style="gap:4px;margin:0"><button data-ppapp="${c.id}" data-sex="${sex}" data-on="${on ? 0 : 1}" style="flex:1">${on ? "✓ approved" : "Approve"}</button>
        <button data-ppedit="${c.id}" data-sex="${sex}" title="Open in the Parts editor">Edit parts</button>
        ${on ? "" : `<button data-pparc="${c.id}" data-sex="${sex}" title="Archive (moves to archive/workshop/paint/)" style="width:auto;padding:2px 8px">✕</button>`}</div></div>`; }).join("");
  return `<div class="row"><b>Puppets</b><span class="hint">the approved one is what the game gets</span></div>
    <div class="cands pcands">${cands || `<p class="hint">No puppets yet: cut the approved figure.</p>`}</div>`;
}
async function saveRow(sex) {   // a row's text: the body (races.json) and the clothes and hidden-ends words (paint.json)
  if (unsaved(sex, ["sex"])) { const doc = RC.st.spec; doc.sexes[sex] = draft(`sex:${sex}`, doc.sexes[sex]).trim();
    await post("character.save_races", { spec: doc }); }
  if (unsaved(sex, ["pcl", "pex"])) {
    const sp = JSON.parse(JSON.stringify(RC.pspec.spec)), e = sp.sexes[sex] || (sp.sexes[sex] = {});
    e.extra = draft(`pex:${sex}`, e.extra).trim(); e.clothes = draft(`pcl:${sex}`, e.clothes).trim();
    await post("character.save_paint_spec", { spec: sp }); }
  ["sex", "pcl", "pex"].forEach(k => delete RCD[`${k}:${sex}`]); await loadRace();
}
function renderRaceGrid() {
  const a = document.activeElement;   // don't re-render under the cursor while a prompt is being typed
  if ($("raceGrid").contains(a) && ["TEXTAREA", "INPUT"].includes(a.tagName)) return;
  $("raceGrid").innerHTML = Object.entries(SEXES).map(([sex, label]) => `<div class="card"><h2 style="margin-top:0">${label}</h2>
    ${promptField(`sex:${sex}`, `Body (${sex})`, RC.st.spec.sexes[sex], 2, `Every race's ${sex}: used by figures made without a look (a look has its own body words) and by the cut's hidden ends.`)}
    ${RC.pspec ? promptField(`pcl:${sex}`, `Clothes (${sex})`, paintSex(sex).clothes, 1, `What every ${sex} figure wears, in any look; the cut's hidden ends use it too.`) : ""}
    <div class="row"><button data-rowsave="${sex}">Save body and clothes</button></div>
    ${figures(sex)}<div style="border-top:1px solid var(--line);margin-top:8px;padding-top:8px">${cutRow(sex)}${puppetList(sex)}</div></div>`).join("");
  document.querySelectorAll("#raceGrid [data-draft]").forEach(t => t.oninput = () => { RCD[t.dataset.draft] = t.value; });
  document.querySelectorAll("[data-rowsave]").forEach(btn => btn.onclick = guard(() => saveRow(btn.dataset.rowsave)));
  document.querySelectorAll("[data-cut]").forEach(btn => btn.onclick = guard(async () => {
    const sex = btn.dataset.cut, seed = +document.querySelector(`[data-cutseed="${sex}"]`).value;
    if (unsaved(sex)) throw new Error("Save this row's text first (it'd be ignored).");
    await queue([{ kind: "cut", build: `${RC.race}.${sex}`, seed, blank: document.querySelector(`[data-cutblank="${sex}"]`).checked, label: `${RC.race} · ${sex} · cut` }]); }));
  document.querySelectorAll("[data-cutjoints]").forEach(btn => btn.onclick = guard(() => openJoints(`${RC.race}.${btn.dataset.cutjoints}`)));
  document.querySelectorAll("[data-ppapp]").forEach(btn => btn.onclick = guard(async () => {
    await post("character.approve_paint", { build: `${RC.race}.${btn.dataset.sex}`, candidate: btn.dataset.ppapp, on: btn.dataset.on === "1" }); await loadRace(); }));
  document.querySelectorAll("[data-pparc]").forEach(btn => btn.onclick = guard(async () => {
    await post("character.archive_paint", { build: `${RC.race}.${btn.dataset.sex}`, candidate: btn.dataset.pparc }); await loadRace(); }));
  document.querySelectorAll("[data-ppedit]").forEach(btn => btn.onclick = guard(async () => {
    openInEditor({ build: `${RC.race}.${btn.dataset.sex}`, paint: btn.dataset.ppedit }); }));
  document.querySelectorAll("[data-rgen]").forEach(btn => btn.onclick = guard(async () => {
    const sex = btn.dataset.rgen, f = btn.dataset.f, n = +$("raceN").value, seed = +$("raceSeed").value;
    if (unsaved(sex, ["sex", "pcl"])) throw new Error("Save the body and clothes first (they'd be ignored).");
    await queue([{ kind: "race", race: RC.race, sex, facing: f, n, seed, label: `${RC.race} · ${sex} · ${f}` }]);
    $("raceSeed").value = seed + n; }));
  document.querySelectorAll("[data-rap]").forEach(btn => btn.onclick = guard(async () => {
    await post("character.approve_mannequin", { build: `${RC.race}.${btn.dataset.sex}`, facing: btn.dataset.f, file: btn.dataset.rap }); await loadRace(); }));
  document.querySelectorAll("[data-rdel]").forEach(btn => btn.onclick = guard(async () => {
    await post("character.archive_mannequin", { build: `${RC.race}.${btn.dataset.sex}`, facing: btn.dataset.f, file: btn.dataset.rdel }); await loadRace(); }));
}
async function saveRaceSpec() {
  const doc = RC.st.spec, r = doc.races[RC.race];
  r.traits = $("raceTraits").value.trim();
  r.description = $("raceDesc").value.trim();
  const h = +$("raceHeight").value;
  if (!(h >= 0.4 && h <= 1.3)) throw new Error("Height is between 0.4 and 1.3.");
  if (h === 1) delete r.height; else r.height = h;
  if ($("raceFrom").value) { r.from = $("raceFrom").value; r.from_edit = $("raceFromEdit").value.trim(); }
  else { delete r.from; delete r.from_edit; }
  await post("character.save_races", { spec: doc }); $("raceStatus").textContent = " saved"; await loadRace();
}
document.querySelector('.tab[data-t="races"]').addEventListener("click", guard(initRaces));
RC.busy = false;
setInterval(() => {   // refresh while race jobs run, and once more when the queue goes idle
  if (!RC.inited || !document.querySelector('.tab[data-t="races"]').classList.contains("on")) return;
  const busy = jobs.some(j => j.status === "running" || j.status === "queued");
  if (busy || RC.busy) loadRace().catch(() => {});
  RC.busy = busy;
}, 4000);

// <exports>
export { ORDER, RC, RCD, cutRow, draft, fillSharedPrompts, figures, fitWarn, initRaces, loadRace, progressCard, promptField, puppetList, renderRaceGrid, saveRaceSpec, saveRow };
// </exports>
