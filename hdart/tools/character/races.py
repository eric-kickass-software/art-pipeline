"""Character Workshop, Races tab: the race mannequins and figures (specs/races.json), their backs, the lineup and the
skin ramp preview.

A race has one A-pose unisex mannequin (the Template's reference art): the front is painted from the style + race text
(or edited from another race's front, `from`), the back is an edit of the approved front. Male and female each have a
figure (front: text to image in the same style, with the build's own body; back: an edit of the approved front): the
approved figures are the lineup, and hdart.tools.character.puppet_cut cuts them into puppets. A figure front can also be
made in a **look** (races.json `looks`: another art style, optionally from a Limner portrait as the reference image), so
the lineup shows the same cast in several styles. Candidates are PNGs under
sprites/ai/candidates/<race>/<sex>/, listed with their approval in workshop.json (hdart.tools.character.workshop). Job
kind "race".

    races_doc / save_races, race_needs / race_prompt, gen_race, approve_race, race_state, lineup, archive_base, ramp_preview
    looks / look_reference / gen_lineup   the figure styles, a look's Limner portrait, one job per race x gender x look
    clean_figure   a bald twin of a figure front (FLUX edit, FIGURE_CLEAN) as a new candidate, figure-checked (job "race_clean")
    legs_twin_of   a legs twin (figure_legs.turn_legs) of the approved figure: approving it keeps the pair approved
    back_from_front(front_img, seed)   the older double-sided card: the back repainted from the mirrored front
"""
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from hdart.core import comfy, config, jobs, store
from hdart.imaging import imageops, levels, palette
from hdart.tools.character import figure_check, workshop as ws

BIG = 512   # the size (px) FLUX paints a unisex mannequin at
FIG = 1024  # the size (px) of a male / female figure: it is cut into the puppet as it is (hdart.tools.character.puppet_cut)


# ----------------------------------------------------------------------------- races (Workshop "Races" tab)
# A race = three A-pose mannequins: <race>.unisex (generated), <race>.male / <race>.female (edits of the unisex front that
# keep head, face, pose, scale and feet), each with a back made as an edit of its front (perspective-correct 3/4 back).


def races_path() -> Path:
    """specs/races.json: the races and their mannequin prompts."""
    return config.specs_dir() / "races.json"


SEXES = ("unisex", "male", "female")
# The unisex mannequin is the Template's reference art (512 px, pixel LoRA). Male and female have a figure each (2026-11-28):
# free text-to-image at FIG px in the shared style, with the build's own body shape; its back is an edit of its front.
# Approved figures are the lineup (lineup()); puppet_cut cuts them into puppets, so nothing forces them into the Template.
FIGURE_SEXES = ("male", "female")
FIGURE_BACK = ("Show this exact character from behind: a three-quarter back view facing away to the right, seen slightly "
               "from above, back of the bald head, no face visible, the same A-pose (both arms straight out and down about "
               "30 degrees from the body with white space between arm and torso, legs apart at shoulder width), the same "
               "body, skin and underwear seen from behind. Same art style, same colours, same size and position in the "
               "frame, plain white background, nothing beneath the feet.")
# A clean twin (clean_figure): the FLUX edit that takes hair off a figure front the figure check flagged.
FIGURE_CLEAN = ("The same character, completely bald, no hair or ponytail, nothing else changed: the same face, ears, "
                "pose, body, skin, underwear, art style, colours, size and position in the frame, plain white background.")
CLEAN_TRIES = 3   # seeds clean_figure tries before it gives up on a twin that passes the figure check
RACE_TAIL = ("Same pixel art style, same colours, same size and position in the frame, plain white background, "
             "nothing beneath the feet.")


def races_doc() -> dict:
    """specs/races.json: races (traits, prompts, `from`, flags), sexes, pose, base body."""
    return json.loads(races_path().read_text(encoding="utf-8"))


def save_races(doc: dict) -> dict:
    """Check and write specs/races.json (lowercase ids; a `from` race must exist)."""
    for rid, r in doc.get("races", {}).items():
        if not rid.replace("_", "").isalnum() or not rid.islower():
            raise ValueError(f"Race ids are lowercase letters, digits and _: {rid!r}")
        if r.get("from") and r["from"] not in doc["races"]:
            raise ValueError(f"{rid}: `from` race {r['from']!r} doesn't exist")
    for lid, L in doc.get("looks", {}).items():
        if not lid.replace("_", "").isalnum() or not lid.islower():
            raise ValueError(f"Look ids are lowercase letters, digits and _: {lid!r}")
        if not (L.get("text") or "").strip():
            raise ValueError(f"The look {lid!r} needs its style text.")
    races_path().write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc


def race_build(race: str, sex: str) -> str:
    """The build id of a race and sex: "<race>.<sex>"."""
    return f"{race}.{sex}"


def approved(s: dict, build: str, facing: str) -> str | None:
    """The approved mannequin image (relative to the AI folder) of a build and facing in workshop state s."""
    return s["builds"].get(build, {}).get(facing, {}).get("approved")


def race_needs(race, sex, facing, s=None, doc=None):
    """What a generation step starts from: ("txt2img", None) or ("edit", rel of the source image). Raises when the
    prerequisite isn't approved yet."""
    s = s or ws.load_state(); doc = doc or races_doc()
    r = doc["races"][race]
    if sex not in SEXES:
        raise ValueError(f"Unknown sex {sex!r}: unisex, male or female.")
    if facing == "back":
        src = approved(s, race_build(race, sex), "front")
        if not src:
            raise ValueError(f"Approve the {race} {sex} front first.")
        return "edit", src
    if sex == "unisex":
        if r.get("from"):
            src = approved(s, race_build(r["from"], "unisex"), "front")
            if not src:
                raise ValueError(f"{race} starts from {r['from']}: approve the {r['from']} unisex front first.")
            return "edit", src
        return "txt2img", None
    return "txt2img", None   # a male / female figure: its own text-to-image, so it keeps its own body


def figure_clothes(sex: str) -> str:
    """What a figure wears: the sex's clothes of the Paint step (specs/paint.json, the Race tab's Clothes field)."""
    doc = json.loads((config.specs_dir() / "paint.json").read_text(encoding="utf-8"))
    return (doc.get("sexes", {}).get(sex, {}).get("clothes") or "plain grey underwear, bald head, barefoot").strip()


# ----------------------------------------------------------------------------- looks (figure styles)
# A look = one art style a male / female figure front can be made in (races.json `looks`: {name, text, lora?, size?,
# reference?, ref_prompt?}). Its prompt = the look's text + the shared pose + the race's words + the gender's plain body
# (`look_bodies`: no style words, unlike sexes.<sex>, which carries the Race tab's own style) + the clothes + the framing
# group. `reference: "limner_portrait"` makes the figure an edit of an approved Limner portrait of that race and gender
# (the character, in the portraits' style). No look = the Race tab's wording, as before.
LOOK_BODIES = {"male": "an adult man: broad shoulders, a flat chest, narrow hips, athletic build, clean open hands",
               "female": "an adult woman: narrower shoulders, a bust, a defined waist, wider hips, athletic build, clean open hands"}
LOOK_REF = ("A new character drawn by the same artist in exactly the art style, linework, shading and colour mood of the "
            "reference image, on a plain white background, no hair, no armour, no weapons, no props:")


def looks(doc=None) -> dict:
    """The figure looks of races.json: {id: {name, text, ...}} (empty when the spec has none)."""
    return (doc or races_doc()).get("looks", {})


def look_reference(race, sex, seed=0):
    """The Limner portrait a reference look starts from: an approved portrait of that race and gender (entries
    "portrait.[<race>.]<archetype>.<class>.<m|f>", no race = human), picked by the seed. None when there is none."""
    from hdart.tools.limner import limner
    g = {"male": "m", "female": "f"}.get(sex)
    hits = []
    for eid, cid in sorted(limner.state_store().load().get("approved", {}).get("portraits", {}).items()):
        p = eid.split(".")
        if p[-1] != g or (p[1] if len(p) == 5 else "human") != race:
            continue
        f = limner.entry_dir("portraits", eid) / cid / "master.png"
        if f.exists():
            hits.append(f)
    return hits[seed % len(hits)] if hits else None


def look_spec(doc, look, sex, facing):
    if not look:
        return None
    if look not in looks(doc):
        raise ValueError(f"Unknown look {look!r}: {', '.join(looks(doc)) or 'races.json has no looks'}.")
    if sex not in FIGURE_SEXES or facing != "front":
        raise ValueError("A look is for a male or female figure front (a back follows its approved front).")
    return looks(doc)[look]


def _square(im, size, nearest=False):
    """im on a white size x size canvas: a square image resized, any other shape fitted inside and centred."""
    if im.size[0] == im.size[1]:
        return im.resize((size, size), Image.NEAREST if nearest else Image.LANCZOS)
    im = im.copy(); im.thumbnail((size, size), Image.LANCZOS)
    sq = Image.new("RGB", (size, size), "white")
    sq.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return sq


def race_prompt(race, sex, facing, doc=None, st=None, look=""):
    doc = doc or races_doc(); st = st or ws.style()
    r = doc["races"][race]
    body = doc.get("base_body", "")
    L = look_spec(doc, look, sex, facing)
    if L:
        parts = [L["text"], doc["pose"], r["traits"], r.get("description", ""),
                 doc.get("look_bodies", {}).get(sex) or LOOK_BODIES[sex], "wearing only " + figure_clothes(sex),
                 "neutral expression", ws.style_text(st, ("framing",)) if "framing" in st["groups"] else ""]
        return ", ".join(p.strip().rstrip(".,") for p in parts if p and p.strip())
    if facing == "back" and sex in FIGURE_SEXES:
        return FIGURE_BACK
    if facing == "back":
        return ("Show this exact character from behind: a three-quarter back view facing away to the right, seen slightly "
                "from above, back of the head, no face visible, the same A-pose (both arms straight out and down about 30 "
                "degrees from the body with white space between arm and torso, legs apart at shoulder width), the same "
                f"{body}, no ground shadow. " + RACE_TAIL)
    if sex == "unisex" and r.get("from"):
        return r["from_edit"] + " " + RACE_TAIL
    if sex == "unisex":
        groups = [g for g in doc.get("style_groups", ws.ORDER) if g in st["groups"]]
        parts = [ws.style_text(st, tuple(groups)), doc["pose"], r["traits"], r.get("description", ""),
                 doc["sexes"]["unisex"], body]
        return ", ".join(p.strip() for p in parts if p and p.strip())
    groups = [g for g in doc.get("style_groups", ws.ORDER) if g in st["groups"]]
    parts = [ws.style_text(st, tuple(groups)), doc["pose"], r["traits"], r.get("description", ""), doc["sexes"][sex],
             "wearing only " + figure_clothes(sex), "neutral expression", body]
    return ", ".join(p.strip().rstrip(".,") for p in parts if p and p.strip())


def gen_race(race, sex, facing, n=4, seed=1, look=""):
    """Queue job: candidates for one race mannequin step. Each candidate records the image it was made from (and a
    figure front its `look` and, for a reference look, the Limner portrait it started from)."""
    doc = races_doc(); s = ws.load_state()
    mode, src = race_needs(race, sex, facing, s, doc)
    L = look_spec(doc, look, sex, facing)
    prompt = race_prompt(race, sex, facing, doc, look=look)
    build = race_build(race, sex)
    b = s["builds"].setdefault(build, {"race": race, "sex": sex})
    b.setdefault("front", {}); b.setdefault("back", {})   # a build that only had a paint so far has neither
    out = ws.candidates_dir() / race / sex
    out.mkdir(parents=True, exist_ok=True)
    cands = []
    name = comfy.upload(ws.ai_dir() / src) if mode == "edit" else None
    fig = sex in FIGURE_SEXES; big = FIG if fig else BIG   # figures: full size, no pixel LoRA (they are the final art)
    for k in range(n):
        sd = seed + k; m = {"from": src, "seed": sd}
        if mode == "edit":
            nodes = comfy.build_edit(name, prompt, seed=sd, lora_strength=0.0 if fig else 0.6,
                                     prefix=f"hdart/race_{race}_{sex}_{facing}")
        elif L and L.get("reference"):
            ref = look_reference(race, sex, sd)
            if ref is None:
                raise ValueError(f"The look {look!r} starts from a Limner portrait: approve a {race} {sex} portrait in Limner first.")
            nodes = comfy.build_edit(comfy.upload(ref), (L.get("ref_prompt") or LOOK_REF) + " " + prompt, seed=sd,
                                     lora_strength=0.0, prefix=f"hdart/race_{race}_{sex}_{look}")
            m["ref"] = "/".join(ref.parts[-3:-1])   # "<portrait entry>/<candidate>"
        else:
            size = int(L.get("size", big)) if L else big
            lora = float(L.get("lora", 0.0)) if L else (0.0 if fig else 1.0)
            nodes = comfy.build_txt2img(prompt, size, size, seed=sd, lora_strength=lora, prefix=f"hdart/race_{race}")
        dst = out / (f"{facing}_{look}_s{sd}_{int(time.time())}.png" if look else f"{facing}_s{sd}_{int(time.time())}.png")
        _square(comfy.image(nodes).convert("RGB"), big, nearest=bool(L and L.get("lora"))).save(dst)
        r_ = ws.rel(dst)
        cands.append(r_)
        if look:
            m["look"] = look
        b[facing].setdefault("meta", {})[r_] = m
    with ws.edit_state() as s:   # merge: approvals may have happened while ComfyUI ran
        b2 = s["builds"].setdefault(build, {"race": race, "sex": sex})
        b2.setdefault("front", {}); b2.setdefault("back", {})
        b2[facing]["candidates"] = cands + [c for c in b2[facing].get("candidates", []) if c not in cands]
        b2[facing].setdefault("meta", {}).update(b[facing]["meta"])
    return cands


def clean_figure(build, file, seed=1, tries=CLEAN_TRIES) -> dict:
    """Queue job: a bald twin of a male / female figure front: a FLUX edit of `file` (FIGURE_CLEAN), saved as a new
    front candidate of the same build (the original and the approval stay as they are). Each twin gets the figure check;
    one that still has hair is archived and the next seed tried, up to `tries`; when none passes, the last one stays a
    candidate with its failing verdict. Meta: `from` (= file), `seed`, the original's `look` / `ref`, and `clean`
    {of, check {flag, note, hair, other}, tries}. Returns {file (the twin), passed, tried [{seed, file, flag, note}]}."""
    race, _, sex = build.partition(".")
    if sex not in FIGURE_SEXES:
        raise ValueError(f"A clean twin is for a male or female figure ('<race>.male' / '<race>.female'), not {build!r}.")
    d = ws.load_state()["builds"].get(build, {}).get("front") or {}
    if file not in d.get("candidates", []) or not (ws.ai_dir() / file).exists():
        raise ValueError(f"{file!r} isn't a {build} front candidate.")
    orig = d.get("meta", {}).get(file, {})
    out = ws.candidates_dir() / race / sex
    out.mkdir(parents=True, exist_ok=True)
    name = comfy.upload(ws.ai_dir() / file)
    look = orig.get("look", ""); tried = []; keep = m = None
    for k in range(max(1, int(tries))):
        sd = seed + k
        nodes = comfy.build_edit(name, FIGURE_CLEAN, seed=sd, lora_strength=0.0, prefix=f"hdart/race_{race}_{sex}_clean")
        dst = out / f"front_{look + '_' if look else ''}clean_s{sd}_{int(time.time())}.png"
        _square(comfy.image(nodes).convert("RGB"), FIG).save(dst)
        chk = figure_check.check(dst)
        r_ = ws.rel(dst)
        tried.append({"seed": sd, "file": r_, "flag": chk["flag"], "note": chk["note"]})
        if keep:   # the one before failed and a newer one exists: it goes to the archive (nothing is deleted)
            store.archive(ws.ai_dir() / keep, config.archive_dir() / "workshop" / keep)
        keep = r_
        m = {"from": file, "seed": sd, **{x: orig[x] for x in ("look", "ref") if x in orig},
             "clean": {"of": file, "check": {x: chk[x] for x in ("flag", "note", "hair", "other")}, "tries": k + 1}}
        if not chk["flag"]:
            break
    with ws.edit_state() as s:   # merge: approvals may have happened while ComfyUI ran
        f = s["builds"][build].setdefault("front", {})
        f["candidates"] = [keep] + [c for c in f.get("candidates", []) if c != keep]
        f.setdefault("meta", {})[keep] = m
    return {"file": keep, "passed": not m["clean"]["check"]["flag"], "tried": tried}


def legs_twin_of(s: dict, build: str, facing: str, file: str) -> str | None:
    """The figure `file` is a legs twin of (figure_legs.turn_legs: meta `legs.of`) when that figure is the one approved
    in its cell now, else None: approving such a twin keeps the character, only its legs are turned."""
    d = s["builds"].get(build, {}).get(facing) or {}
    of = (d.get("meta", {}).get(file, {}).get("legs") or {}).get("of")
    return of if of and of == d.get("approved") else None


def approve_race(build, facing, file):
    """Approve one race mannequin or figure image. A new front invalidates that build's back, except a legs twin of the
    approved front (legs_twin_of): the same character with other legs, so the back stays approved."""
    with ws.edit_state() as s:
        b = s["builds"][build]
        if b.setdefault(facing, {}).get("approved") == file:
            return b
        twin = legs_twin_of(s, build, facing, file)
        b[facing]["approved"] = file
        if facing == "front" and not twin:
            b.setdefault("back", {}).pop("approved", None)
    return b


def race_state(race):
    """For the Race tab: each build's mannequin (unisex) or figure (male, female) per facing (candidates, approval,
    whether it's stale = made from an image that is no longer the approved source)."""
    doc = races_doc(); s = ws.load_state()
    out = {"race": race, "spec": doc, "builds": {}}
    for sex in SEXES:
        build = race_build(race, sex)
        b = s["builds"].get(build, {"front": {}, "back": {}})
        row = {}
        for f in ("front", "back"):
            d = b.get(f, {})
            try:
                _, src = race_needs(race, sex, f, s, doc); ready = True
            except ValueError as e:
                src, ready = None, str(e)
            meta = d.get("meta", {})
            row[f] = {"candidates": d.get("candidates", []), "approved": d.get("approved"), "ready": ready,
                      "prompt": race_prompt(race, sex, f, doc),
                      "mode": "edit" if (f == "back" or (sex == "unisex" and doc["races"][race].get("from"))) else "txt2img",
                      "stale": {c: bool(meta.get(c, {}).get("from")) and meta[c]["from"] != src
                                and not meta[c].get("clean") and not meta[c].get("legs")
                                for c in d.get("candidates", [])}}   # a twin is made from its own figure
        out["builds"][sex] = row
    pal = palette.palettes_doc()
    out["ramps"] = {n: e for n, e in pal["groups"].get("skin", {}).items() if race in e.get("races", [])}
    return out


def figure_box(path) -> list:
    """[x0, y0, x1, y1, image width, image height]: the figure in an image on white (rows and columns with more than a
    speck of paint)."""
    a = imageops.foreground(Image.open(path).convert("RGB"))
    ys = np.nonzero(a.sum(1) > 3)[0]; xs = np.nonzero(a.sum(0) > 3)[0]
    if not len(ys) or not len(xs):
        return [0, 0, a.shape[1], a.shape[0], a.shape[1], a.shape[0]]
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, a.shape[1], a.shape[0]]


def lineup() -> dict:
    """The lineup: every race x male / female x front / back figure, for judging the style and the body shapes across
    the whole cast before anything is cut. Per cell: its candidates (newest first), the approved one, each one's figure
    box in the image and (fronts) its look ("" = the Race tab's wording), the bald twins (`twins`: twin -> original)
    and the legs twins (`legs`: twin -> original, figure_legs.turn_legs), and whether it can be generated yet; per race
    its `height` (1 = the Template figure's height). `looks`: the looks a front can be made in, [{id, name}]."""
    doc = races_doc(); s = ws.load_state(); rows = []
    for rid, r in doc["races"].items():
        cells = {}
        for sex in FIGURE_SEXES:
            b = s["builds"].get(race_build(rid, sex), {})
            for f in ("front", "back"):
                d = b.get(f) or {}
                try:
                    race_needs(rid, sex, f, s, doc); ready = True
                except ValueError as e:
                    ready = str(e)
                cands = [c for c in d.get("candidates", []) if (ws.ai_dir() / c).exists()]
                meta = d.get("meta", {})
                cells[f"{sex}.{f}"] = {"candidates": cands, "approved": d.get("approved"), "ready": ready,
                                       "boxes": {c: figure_box(ws.ai_dir() / c) for c in cands},
                                       "looks": {c: meta.get(c, {}).get("look", "") for c in cands},
                                       "twins": {c: meta[c]["clean"]["of"] for c in cands if meta.get(c, {}).get("clean")},
                                       "legs": {c: meta[c]["legs"]["of"] for c in cands if meta.get(c, {}).get("legs")}}
        rows.append({"race": rid, "name": r.get("name", rid), "height": float(r.get("height", 1.0)), "cells": cells})
    _lineup_checks(rows)
    return {"races": rows, "sexes": list(FIGURE_SEXES), "facings": ["front", "back"],
            "looks": [{"id": k, "name": v.get("name", k)} for k, v in looks(doc).items()]}


def _lineup_checks(rows: list) -> None:
    """The figure check (`figure_check`: hair and other extras) on the lineup's fronts and approved backs, cached in
    work/cache/figure_check.json. Per cell `checks` {candidate: {flag, note, hair, other}}; a front cell whose approved
    figure has hair while its approved back doesn't also gets `pair` (a note)."""
    want = []
    for row in rows:
        for key, cell in row["cells"].items():
            todo = cell["candidates"] if key.endswith(".front") else [cell["approved"]] * bool(cell["approved"])
            want += [c for c in todo if c in cell["candidates"]]
    res = figure_check.cached([ws.ai_dir() / c for c in want], config.data_dir() / "work" / "cache")
    for row in rows:
        for key, cell in row["cells"].items():
            cell["checks"] = {}
            for c in cell["candidates"]:
                r = res.get(str(ws.ai_dir() / c))
                if r is not None:
                    cell["checks"][c] = {k: r[k] for k in ("flag", "note", "hair", "other")}
        for sex in FIGURE_SEXES:
            fc, bc = row["cells"][f"{sex}.front"], row["cells"][f"{sex}.back"]
            fr, br = fc["checks"].get(fc["approved"]), bc["checks"].get(bc["approved"])
            if fr and br and fr["flag"] and not br["flag"]:
                fc["pair"] = "The approved front has hair and its approved back doesn't: the cut would give them " \
                             "different heads."


def gen_lineup(which=None, n=2, seed=1, missing=True) -> list:
    """Queue figure fronts for the whole cast: one "race" job per race x male / female x look. `which`: look ids
    ("" = the Race tab's wording; None = every look of races.json). `missing`: skip a cell that already has a
    candidate in that look. Returns the job ids."""
    doc = races_doc(); s = ws.load_state()
    which = list(looks(doc)) if which is None else list(which)
    for look in which:
        look_spec(doc, look, "male", "front")
    ids = []
    for look in which:
        for rid in doc["races"]:
            for sex in FIGURE_SEXES:
                d = s["builds"].get(race_build(rid, sex), {}).get("front") or {}
                have = any(d.get("meta", {}).get(c, {}).get("look", "") == look and (ws.ai_dir() / c).exists()
                           for c in d.get("candidates", []))
                if missing and have:
                    continue
                a = {"race": rid, "sex": sex, "facing": "front", "n": n, "seed": seed, "look": look}
                ids.append(jobs.enqueue("race", a, f"{rid} · {sex} · front" + (f" · {look}" if look else ""))["id"])
    return ids


def ramp_preview(build):
    """For the ramp editor: the approved mannequin front/back plus a level map per facing (PNG data URLs: R = level, A = skin)."""
    s = ws.load_state()
    b = s["builds"].get(build, {})
    out = {"build": build, "facings": {}}
    for f in ("front", "back"):
        rel_ = b.get(f, {}).get("approved")
        if not rel_:
            continue
        img = Image.open(ws.ai_dir() / rel_).convert("RGB")
        lev, cent = levels.skin_levels(img, palette.palettes_doc().get("rampSize", 5))
        enc = np.zeros(lev.shape + (4,), np.uint8)
        enc[..., 0] = np.clip(lev, 0, 255)
        enc[..., 3] = np.where(lev >= 0, 255, 0)
        buf = io.BytesIO(); Image.fromarray(enc).save(buf, "PNG")
        out["facings"][f] = {"art": rel_, "levels": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                             "key": cent}
    return out


# archive/workshop/<rel>: archived mannequin candidates, same relative path as under sprites/ai/ (nothing is deleted;
# delete archive/ by hand once you're sure)

def archive_base(build, facing, file=None):
    """Archive mannequin candidates of one build + facing: just `file`, or (no file) every candidate that isn't
    approved, plus the older files in the _base folder the board no longer lists. The approved one never moves.
    Returns how many files moved."""
    with ws.edit_state() as s:
        b = s["builds"].get(build, {}).get(facing, {})
        approved = b.get("approved")
        if file:
            if file == approved:
                raise ValueError("That's the approved mannequin. Approve another one first.")
            rels = {file}
        else:
            rels = {c for c in b.get("candidates", []) if c != approved}
            rels |= {ws.rel(p) for p in (ws.candidates_dir() / build / "_base").glob(f"{facing}_*.png")} - {approved}
        for r in rels:
            if (ws.ai_dir() / r).exists():
                store.archive(ws.ai_dir() / r, config.archive_dir() / "workshop" / r)
        if b:
            b["candidates"] = [c for c in b.get("candidates", []) if c not in rels]
    return len(rels)


# ----------------------------------------------------------------------------- double-sided card: back from the front

def mirror(img: Image.Image) -> Image.Image:
    """The image flipped left to right."""
    return img.transpose(Image.FLIP_LEFT_RIGHT)


BACK_DENOISE = 0.78


def back_prompt(what: str) -> str:
    """The prompt of the double-sided card's back pass."""
    st = ws.style()
    return (f"{ws.style_text(st, ('medium', 'proportions', 'rendering'))}, the same character as the reference seen from "
            f"BEHIND, back view, no face visible, {what}, plain white background")


def _blur_into(img, mask, radius=10):
    from PIL import ImageFilter
    blur = np.asarray(img.filter(ImageFilter.GaussianBlur(radius)))
    a = np.asarray(img).copy()
    a[mask] = blur[mask]
    return a


def _i2i(init, refs, prompt, seed, lora, denoise, mask=None):
    """img2img; `mask` (0..255 array, or bool) limits the redraw to it and keeps everything else exactly."""
    out = comfy.img2img(init, prompt, seed=seed, denoise=denoise, lora=lora, refs=refs, mask=mask, prefix="hdart/ws_back")
    return np.asarray(out.resize((BIG, BIG), Image.NEAREST))


def _outline(a, mask, width=3, colour=(40, 32, 30)):
    """Draw a dark line just inside the mask edge: tells FLUX where the figure ends."""
    inner = mask.copy()
    for _ in range(width):
        inner &= np.roll(inner, 1, 0) & np.roll(inner, -1, 0) & np.roll(inner, 1, 1) & np.roll(inner, -1, 1)
    a = a.copy()
    a[mask & ~inner] = colour
    return a


def _gap_repaint(raw, sil, refs, prompt, seed, lora):
    """Repaint only where FLUX left background inside the silhouette (grown 8 px, soft edge), so those holes get
    real paint instead of the clamp's smear. Only the hole pixels are taken from the repaint."""
    from PIL import ImageFilter
    gap = sil & ~imageops.foreground(Image.fromarray(raw))
    if not gap.any():
        return raw
    soft = np.asarray(Image.fromarray(np.where(imageops.grow_cross(gap, 8) & sil, 255, 0).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(3)))
    pre = imageops.enforce_silhouette(Image.fromarray(raw), sil)
    fix = _i2i(pre, refs, prompt, seed + 100, lora, GAP_DENOISE, mask=np.where(sil, soft, 0))
    out = raw.copy()
    take = imageops.grow_cross(gap, 2) & sil
    out[take] = fix[take]
    return out


GAP_DENOISE = 0.9


def back_from_front(front_img, seed, lora=0.8, what="", denoise=BACK_DENOISE):
    """Mannequin back = reverse side of the front card: img2img from the blurred mirrored front (keeps the
    layout and colours, loses the face), mirrored front as appearance reference. Sampled only inside the
    silhouette (outside held white), with a dark outline along its edge so FLUX fills the shape to the line;
    holes it still leaves get a small repaint, then it's clamped to the silhouette.
    (Tested 2026-10-20: fill 89% -> 99.8%, no smears; eye-white holes filled = no glints on the head.)"""
    m = mirror(front_img.convert("RGB"))
    sil = imageops.figure_mask(m)
    a = _blur_into(m, sil)
    a[~sil] = 255
    a = _outline(a, sil)
    prompt = back_prompt(what or "back of the head and body")
    out = _i2i(Image.fromarray(a), [m], prompt, seed, lora, denoise, mask=sil)
    out = _gap_repaint(out, sil, [m], prompt, seed, lora)
    return imageops.enforce_silhouette(Image.fromarray(out), sil)


# ----------------------------------------------------------------------------- Studio job kinds (hdart.core.jobs)

@jobs.kind("race")
def _job_race(a):
    return gen_race(a["race"], a["sex"], a["facing"], int(a.get("n", 4)), int(a.get("seed", 1)), a.get("look") or "")


@jobs.kind("race_clean")
def _job_race_clean(a):
    return clean_figure(a["build"], a["file"], int(a.get("seed", 1)), int(a.get("tries", CLEAN_TRIES)))
