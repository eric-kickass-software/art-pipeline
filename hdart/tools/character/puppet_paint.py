"""Paint step: the clean puppet template painted per race build, figure first (vault: Hearthdelve - Art Pipeline,
paint tests 2-3, 2026-10-24). Nothing is detected or cut: the template says which part owns every pixel.

  1. figure pass      the template's parts assembled in the rest pose (tinted with the race's skin ramp, briefs zone
                      grey, face marks from the template's face guides) are painted as ONE character (masked img2img)
  2. completion pass  the parts laid out apart (exploded sheet), each filled with its painted visible pixels; only the
                      hidden areas (round ends under the parent, torso under the arms) are masked and FLUX fills them
  3. cleanup          near-white leftovers cleared, only each part's main piece kept
  4. outline          FLUX's silhouette line replaced by one even outline, left out where a part crosses the interior
                      of the next part at a joint (no ball-joint rings), always kept on the figure's outer silhouette
The back view uses the painted front figure as its reference image.

    paint(build, n, seed)     -> candidate ids, each in sprites/ai/paint/<build>/<id>/ (parts/<view>/<part>.png, figures,
                                 rest_<view>.png, walk_<view>.gif, meta.json)
    approve / archive / state / save_parts (Workshop Parts editor) / preview
"""
import json, shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from hdart.core import config, comfy, jobs, store
from hdart.imaging import imageops, palette
from hdart.tools.character import races, rig, workshop as ws, puppet as pp, puppet_template as pt
from hdart.imaging.levels import blank_face, skin_cut, skin_key, skin_mask

S, SHEET, GAP, MARGIN = rig.S, 1024, 14, 24
D_FIGURE, D_COMPLETE = 0.8, 0.9
D_ART, D_ART_SEX, D_BLANK, FACE_INSET = 0.6, 0.75, 0.35, 14   # figure pass over mannequin art (unisex, gendered); face removal (light: more redraws eyes)
OUTLINE_W, OUTLINE_BAND = 4, 7
LINE = (40, 32, 30)
BRIEFS = ((92, 94, 100), (176, 178, 184))
SKIN_DEFAULT = ((150, 92, 66), (232, 176, 138))
VIEWS = ("front", "back")


def spec_path() -> Path:
    """specs/paint.json: the paint prompts (edited in the Workshop's Race tab)."""
    return config.specs_dir() / "paint.json"


def out_dir(build):
    return ws.ai_dir() / "paint" / build


# ----------------------------------------------------------------------------- prompts and colours

def spec():
    return json.loads(spec_path().read_text(encoding="utf-8"))


def save_spec(doc):
    """Validate + write specs/paint.json (Workshop: Paint block fields, Shared prompts card, AI fix row)."""
    old = spec()
    for k in ("figure", "complete"):
        for v in VIEWS:
            t = (doc.get(k) or {}).get(v)
            if not isinstance(t, str) or "{body}" not in t:
                raise ValueError(f"{k}.{v} must be text containing {{body}}")
    if "{body}" not in str(doc.get("fix", "")):
        raise ValueError("fix must contain {body}")
    for sex, e in (doc.get("sexes") or {}).items():
        if not isinstance(e, dict) or not all(isinstance(e.get(x, ""), str) for x in ("extra", "clothes")):
            raise ValueError(f"sexes.{sex} needs text fields extra and clothes")
    if doc.get("face_guide", "keyed") not in ("faint", "marks", "keyed"):
        raise ValueError("face_guide is keyed, faint or marks")
    out = {"_doc": old.get("_doc", ""), "face_guide": doc.get("face_guide", old.get("face_guide", "keyed")),
           "style_groups": doc.get("style_groups") or old["style_groups"],
           "figure": doc["figure"], "back_reference": str(doc.get("back_reference", "")),
           "mannequin_reference": str(doc.get("mannequin_reference", old.get("mannequin_reference", ""))),
           "blank": str(doc.get("blank", old.get("blank", ""))), "complete": doc["complete"],
           "fix": doc["fix"], "sexes": doc.get("sexes") or old["sexes"]}
    spec_path().write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def prompts(build, doc=None):
    """(body text, clothes) for a race build: race traits + description + the gender body (specs/races.json) +
    the paint extra and clothes of its sex (specs/paint.json)."""
    race, sex = build.split(".", 1)
    rd = races.races_doc(); r = rd["races"][race]; e = (doc or spec())["sexes"].get(sex, {})
    body = ", ".join(x.strip() for x in (r.get("traits", ""), r.get("description", ""), rd["sexes"].get(sex, ""), e.get("extra", ""))
                     if x and x.strip())
    return body, e.get("clothes", "").strip() or "bald head, barefoot"


def style_text(doc=None):
    st = ws.style(); groups = (doc or spec()).get("style_groups", ["style", "proportions", "rendering"])
    return ", ".join(st["groups"][g]["text"] for g in groups if g in st["groups"] and st["groups"][g]["text"].strip())


def composed(build, doc=None):
    """The full prompts the Paint step will send for a build, per view: figure pass and completion pass."""
    doc = doc or spec(); body, clothes = prompts(build, doc); style = style_text(doc)
    fill = lambda t: t.replace("{body}", body).replace("{clothes}", clothes)
    r = races.races_doc()["races"][build.split(".", 1)[0]]
    race_text = ", ".join(x.strip() for x in (r.get("traits", ""), r.get("description", "")) if x and x.strip())
    out = {}
    for v in VIEWS:
        fig = f"{style}. {fill(doc['figure'][v])}"
        if v == "back" and doc.get("back_reference"):
            fig += " " + doc["back_reference"]
        if v == "front" and doc.get("mannequin_reference") and mannequin(build.split(".", 1)[0]):
            fig += " " + doc["mannequin_reference"]
        out[v] = {"figure": fig, "complete": f"{style}. {fill(doc['complete'][v])}"}
    out["fix"] = f"{style}. {fill(doc['fix'])}"
    out["blank"] = f"{style}. " + doc.get("blank", "").replace("{race}", race_text)
    return out


def mannequin(race, view="front"):
    """The approved unisex image a race paints from (`paint_from_mannequin` in specs/races.json), else None. Its art is
    what gets painted: the template cuts it up and gives it the rig's bones (from_mannequin)."""
    if not races.races_doc()["races"].get(race, {}).get("paint_from_mannequin"):
        return None
    f = races.approved(ws.load_state(), races.race_build(race, "unisex"), view)
    if not f and view == "back" and mannequin(race):
        raise ValueError(f"{race} paints from its mannequin: approve the unisex back too.")
    return ws.ai_dir() / f if f else None


def mannequin_tint(path):
    """(dark, light) of an image's skin: the medians of the darkest and lightest quarter, outline and background left out."""
    c = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3).astype(int)
    c = c[(c.sum(1) > 150) & (c.min(1) < 215)]
    lum = c.sum(1); lo, hi = np.percentile(lum, (25, 75))
    return tuple(int(x) for x in np.median(c[lum <= lo], 0)), tuple(int(x) for x in np.median(c[lum >= hi], 0))


def skin_ramp(race):
    """(dark, light) init tint: the race's mannequin if it paints from one, else its first skin ramp (specs/palettes.json),
    else a neutral skin."""
    man = mannequin(race)
    if man:
        return mannequin_tint(man)
    try:
        grp = palette.palettes_doc()["groups"].get("skin", {})
        for e in grp.values():
            if race in (e.get("races") or []) and e.get("colors"):
                c = [tuple(int(h.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) for h in e["colors"]]
                return c[1], c[-2]
    except Exception:
        pass
    return SKIN_DEFAULT


# ----------------------------------------------------------------------------- init images

def tinted(rgba, ramp, mask_brief=None):
    """Clay part -> init colours: its shading onto the skin ramp (the briefs zone onto grey), the outline kept dark."""
    rgb = rgba[..., :3].astype(float); lum = rgb.mean(-1)
    t = np.clip((lum - 0.62 * 204) / (0.42 * 204), 0, 1)[..., None]
    col = np.array(ramp[0], float) + (np.array(ramp[1], float) - np.array(ramp[0], float)) * t
    if mask_brief is not None:
        g = np.array(BRIEFS[0], float) + (np.array(BRIEFS[1], float) - np.array(BRIEFS[0], float)) * t
        col[mask_brief] = g[mask_brief]
    col[lum < 100] = LINE
    return np.dstack([col.astype(np.uint8), rgba[..., 3]])


def briefs_zone(V, cov):
    """Torso pixels below the waistband guide (its lower edge is the leg holes)."""
    w = rig.waist(V, S, cov)
    if not w:
        return np.zeros(cov.shape, bool)
    xs = np.array([p[0] for p in w]) * S; ys = np.array([p[1] for p in w]) * S
    yy, xx = np.mgrid[:cov.shape[0], :cov.shape[1]]
    return (cov > 0.5) & (yy > np.interp(xx, xs, ys, left=ys[0], right=ys[-1]))


def face_marks(rgba, fc, mode="marks"):
    """Where the template's face guides say: "faint" = thin lines a little darker than the skin (eye ovals, mouth), so
    the painted head stays faceless and every face comes from the Face tab; "marks" = solid eye ovals (with a highlight)
    and a mouth line (the painted head gets its own face)."""
    if mode == "keyed":   # the head gets its own face, with the irises in the magenta colour key (recolourable,
        im = Image.fromarray(rgba); d = ImageDraw.Draw(im)   # harvested into the Face tab's face set)
        h_ = json.loads((config.specs_dir() / "face.json").read_text(encoding="utf-8")).get("eye_key", "#d020d0").lstrip("#")
        key = tuple(int(h_[i:i + 2], 16) for i in (0, 2, 4)) + (255,)
        e0, e1 = np.array(fc["eyes"][0]) * S, np.array(fc["eyes"][1]) * S; r = 0.16 * np.linalg.norm(e1 - e0)
        for e in (e0, e1):
            d.ellipse([e[0] - r, e[1] - 1.3 * r, e[0] + r, e[1] + 1.3 * r], fill=(40, 30, 28, 255))
            d.ellipse([e[0] - 0.82 * r, e[1] - 1.08 * r, e[0] + 0.82 * r, e[1] + 1.08 * r], fill=(246, 244, 240, 255))
            d.ellipse([e[0] - 0.55 * r, e[1] - 0.75 * r, e[0] + 0.55 * r, e[1] + 0.85 * r], fill=key)
            d.ellipse([e[0] - 0.25 * r, e[1] - 0.6 * r, e[0] + 0.02 * r, e[1] - 0.25 * r], fill=(250, 250, 250, 255))
        m = np.array(fc["mouth"]) * S
        d.line([(m[0] - 0.45 * r, m[1]), (m[0] + 0.45 * r, m[1])], fill=(110, 60, 55, 255), width=max(2, int(r * 0.18)))
        out = np.asarray(im).copy(); out[..., 3] = rgba[..., 3]
        return out
    if mode == "faint":
        im = Image.fromarray(rgba); d = ImageDraw.Draw(im)
        e0, e1 = np.array(fc["eyes"][0]) * S, np.array(fc["eyes"][1]) * S; r = 0.16 * np.linalg.norm(e1 - e0)
        a = rgba[..., 3] > 127; col = tuple(int(c * 0.86) for c in np.median(rgba[a][:, :3], 0)) + (255,)
        for e in (e0, e1):
            d.ellipse([e[0] - r, e[1] - 1.3 * r, e[0] + r, e[1] + 1.3 * r], outline=col, width=2)
        m = np.array(fc["mouth"]) * S
        d.line([(m[0] - 0.45 * r, m[1]), (m[0] + 0.45 * r, m[1])], fill=col, width=2)
        out = np.asarray(im).copy(); out[..., 3] = rgba[..., 3]
        return out
    im = Image.fromarray(rgba); d = ImageDraw.Draw(im)
    e0, e1 = np.array(fc["eyes"][0]) * S, np.array(fc["eyes"][1]) * S; r = 0.1 * np.linalg.norm(e1 - e0)
    for e in (e0, e1):
        d.ellipse([e[0] - r, e[1] - 1.35 * r, e[0] + r, e[1] + 1.35 * r], fill=(40, 30, 28, 255))
        d.ellipse([e[0] - 0.35 * r, e[1] - 0.9 * r, e[0] + 0.1 * r, e[1] - 0.35 * r], fill=(245, 245, 245, 255))
    m = np.array(fc["mouth"]) * S
    d.line([(m[0] - 0.8 * r, m[1]), (m[0] + 0.8 * r, m[1])], fill=(110, 60, 55, 255), width=max(2, int(r * 0.3)))
    out = np.asarray(im).copy(); out[..., 3] = rgba[..., 3]
    return out


def inits_for(spec, view, parts, ramp, guide="keyed"):
    V = spec["views"][view]
    out = {n: tinted(parts[n][0], ramp, briefs_zone(V, parts[n][0][..., 3] / 255) if n == "torso" else None)
           for n in V["order"]}
    fc = V["shapes"]["head"].get("face")
    if fc:
        out["head"] = face_marks(out["head"], fc, guide)
    return out


# ----------------------------------------------------------------------------- layout (exploded sheet)

def layout(parts, order, V):
    """Push every part out from the body centre until no two (grown) parts touch, then fit the sheet."""
    PXS = pp.PX * S
    crops = {}
    for n in order:
        a = parts[n][0][..., 3] > 8; ys, xs = np.nonzero(a)
        crops[n] = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
    C = (np.array(V["joints"]["neck"]) + np.array(V["joints"]["pelvis"])) / 2 * S
    cent = {n: np.array([(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]) for n, c in crops.items()}
    for f in np.arange(1.1, 3.0, 0.05):
        occ = np.zeros((4 * PXS, 4 * PXS), bool); ok = True; place = {}
        for n in order:
            x0, y0, x1, y1 = crops[n]; off = (cent[n] - C) * (f - 1)
            px, py = int(x0 + off[0]) + PXS, int(y0 + off[1]) + PXS
            m = Image.fromarray(np.where(parts[n][0][y0:y1, x0:x1, 3] > 8, 255, 0).astype(np.uint8))
            m = np.asarray(m.filter(ImageFilter.MaxFilter(2 * (GAP // 2) + 1))) > 0
            reg = occ[py:py + m.shape[0], px:px + m.shape[1]]
            if (reg & m).any():
                ok = False; break
            reg |= m; place[n] = (px, py)
        if ok:
            break
    if not ok:   # still touching at the widest push (pieces sharing a centre, e.g. a boot's shin and foot, or a cut
        size = {n: (crops[n][2] - crops[n][0] + 2 * GAP, crops[n][3] - crops[n][1] + 2 * GAP) for n in order}   # figure's
        wide = max(max(w for w, _ in size.values()), 1.15 * float(np.sqrt(sum(w * h for w, h in size.values()))))   # parts):
        x = y = tall = 0; place = {}                                                 # rows that make a square-ish sheet,
        for n in order:                                                              # so every piece stays as big as it can
            w, h = size[n]
            if x and x + w > wide:
                x, y, tall = 0, y + tall, 0
            place[n] = (x, y); x += w; tall = max(tall, h)
    X0 = min(place[n][0] for n in order); Y0 = min(place[n][1] for n in order)
    X1 = max(place[n][0] + crops[n][2] - crops[n][0] for n in order); Y1 = max(place[n][1] + crops[n][3] - crops[n][1] for n in order)
    k = min((SHEET - 2 * MARGIN) / (X1 - X0), (SHEET - 2 * MARGIN) / (Y1 - Y0))
    ox = (SHEET - (X1 - X0) * k) / 2; oy = (SHEET - (Y1 - Y0) * k) / 2
    return {n: (crops[n], (ox + (place[n][0] - X0) * k, oy + (place[n][1] - Y0) * k), k) for n in order}


def placed(lay: dict, n: str) -> tuple:
    """Where part n sits on the exploded sheet `lay` (layout()): (its crop box on the canvas, x, y, width, height on
    the sheet)."""
    (x0, y0, x1, y1), (px, py), k = lay[n]
    return (x0, y0, x1, y1), round(px), round(py), max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k))


def build_sheet(order, lay, imgs):
    sheet = Image.new("RGB", (SHEET, SHEET), (255, 255, 255)); mask = np.zeros((SHEET, SHEET), bool)
    for n in order:
        (x0, y0, x1, y1), px, py, w, h = placed(lay, n)
        im = Image.fromarray(imgs[n][y0:y1, x0:x1]).resize((w, h), Image.LANCZOS)
        sheet.paste(im.convert("RGB"), (px, py), im)
        mask[py:py + h, px:px + w] |= np.asarray(im)[..., 3] > 100
    return sheet, mask


def unsheet_one(painted, base, lay, n):
    (x0, y0, x1, y1), px, py, w, h = placed(lay, n)
    crop = painted.crop((px, py, px + w, py + h)).resize((x1 - x0, y1 - y0), Image.LANCZOS)
    new = base.copy(); new[y0:y1, x0:x1, :3] = np.asarray(crop)
    return new


# ----------------------------------------------------------------------------- ComfyUI passes

def run_pass(init: Image.Image, mask, prompt: str, seed: int, denoise: float, tag: str, refs=()) -> Image.Image:
    """One masked img2img pass at the init's size (`tag` names it in logs only); `refs` are image paths. A float
    mask is per-pixel weights (Differential Diffusion), a bool one redraw / keep."""
    m = np.asarray(mask)   # float = per-pixel weights (Differential Diffusion), else redraw / keep
    out = comfy.img2img(init, prompt, seed=seed, denoise=denoise, refs=[Image.open(r).convert("RGB") for r in refs],
                        mask=m if m.dtype.kind == "f" else m.astype(bool), prefix="hdart/paint")
    return out.resize(init.size, Image.LANCZOS)


def owners(parts, order):
    """Which part shows at each pixel of the rest pose (the last one drawn wins): each part's visible mask."""
    N = next(iter(parts.values()))[0].shape[0]; own = np.full((N, N), -1)
    for i, n in enumerate(order):
        own[parts[n][0][..., 3] > 127] = i
    return {n: own == i for i, n in enumerate(order)}


def figure_pass(order, inits, prompt, seed, tag, refs=(), denoise=None):
    N = next(iter(inits.values())).shape[0]
    comp = Image.new("RGBA", (N, N))
    for n in order:
        comp.alpha_composite(Image.fromarray(inits[n]))
    a = np.asarray(comp)[..., 3] > 127; ys, xs = np.nonzero(a)
    pad = 30; x0, y0, x1, y1 = xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad
    side = max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    box = (cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side)
    bg = Image.new("RGBA", (N, N), (255, 255, 255, 255)); bg.alpha_composite(comp)
    init = bg.convert("RGB").crop(box).resize((SHEET, SHEET), Image.LANCZOS)
    m = Image.fromarray(np.where(a, 255, 0).astype(np.uint8)).crop(box).resize((SHEET, SHEET), Image.NEAREST)
    painted = run_pass(init, np.asarray(m.filter(ImageFilter.MaxFilter(5))) > 0, prompt, seed, denoise or D_FIGURE, tag, refs)
    back = Image.new("RGB", (N, N), (255, 255, 255)); back.paste(painted.resize((side, side), Image.LANCZOS), box[:2])
    return painted, np.asarray(back)


def _head_run(px, box, weights, prompt, seed, denoise, tag, refs=()):
    """A masked pass on the square `box` of the rest-pose RGB `px` at sheet size; returns the painted full-size RGB."""
    side = box[2] - box[0]; crop = lambda a: Image.fromarray(a).crop(box)
    init = crop(px).resize((SHEET, SHEET), Image.LANCZOS)
    w = np.asarray(crop((weights * 255).astype(np.uint8)).resize((SHEET, SHEET), Image.BILINEAR), np.float32) / 255
    out = np.asarray(px).copy()
    out[box[1]:box[3], box[0]:box[2]] = np.asarray(run_pass(init, w, prompt, seed, denoise, tag, refs).resize((side, side), Image.LANCZOS))
    return out


def from_mannequin(spec_, view, parts, ramp, race, guide):
    """The race's mannequin cut up by the template (hdart.tools.character.mannequin_fit) and laid on its bones: the
    parts and inits the figure pass starts from, with the art's own silhouette (ears and all), and each part's fit
    score. Template pixels stay only where they lie inside the figure (the hidden joint ends), or all of them for a part
    that didn't fit: the template decides there and FLUX paints what the art can't give. Joints and pivots aren't
    touched."""
    from hdart.tools.character import mannequin_fit as mf
    V = spec_["views"][view]; order = V["order"]; img = Image.open(mannequin(race, view)).convert("RGB")
    fits, fg = mf.fit(V, parts, img); art = mf.cut(V, parts, img, fits, fg)
    inits = inits_for(spec_, view, parts, ramp, guide); figure = np.any([art[n][..., 3] > 127 for n in order], 0)
    brief = briefs_zone(V, parts["torso"][0][..., 3] / 255); out = {}
    for n in order:
        a = art[n][..., 3] > 127; tmpl = parts[n][0][..., 3] > 127; poor = fits[n].score < mf.FLAG or not (a & tmpl).any()
        if poor:
            a = a & tmpl
        alpha = np.where(a | (tmpl & (figure | poor)), 255, 0).astype(np.uint8)
        paint_ = a & ~brief if n == "torso" else a
        inits[n] = inits[n].copy(); inits[n][paint_, :3] = art[n][paint_, :3]; inits[n][..., 3] = alpha
        h = parts[n][0].copy(); h[..., 3] = alpha; out[n] = (h,) + tuple(parts[n][1:])
    return out, inits, {n: round(f.score, 2) for n, f in fits.items()}


def line_width(a, px, med, most=FACE_INSET) -> int:
    """How thick a part's outline is (px): how many rings in from its silhouette `a` are mostly line-dark (much darker
    than the skin colour `med`; shading near the edge doesn't count)."""
    dark = px.sum(-1) < 0.55 * float(np.sum(med))
    for d in range(most):
        nxt = imageops.erode_cross(a, 1); ring = a & ~nxt
        if not ring.any() or dark[ring].mean() < 0.5:
            return d
        a = nxt
    return most


# Face feature removal. Sizes are in face units s (the mean of the eye spacing and the eyes-to-mouth distance, from the
# template's face guides), so semichibi and anime heads tune alike. Areas are (left, right, up, down) extents.
FEATURES = dict(
    eye=(0.75, 0.55, 0.8, 0.4),           # each eye with its brow
    nose=(0.45, 0.4, 0.3, 0.3), nose_at=0.55, nose_dx=0.1,   # between the eyes and the mouth, toward the facing side
    mouth=(0.65, 0.85, 0.45, 0.45), mouth_dx=0.2,            # wide: tusks and a grin reach past the guide
    reach=0.12,       # a mark may run this far past its area
    out_max=0.5,      # a dark line with more than this share beyond reach runs on out of the face (jaw, neck): stays
    halo=0.1, halo_c=14,   # the soft pixels around a mark that go with it (this far from the skin colour)
    white=0.2, white_sat=0.1,   # eye whites (near-neutral, light) next to a mark go with it
    strong_l=0.6, strong_c=80,  # a mark: this much darker than the local skin, or this far from its colour
    weak_l=0.86, weak_c=38,     # its soft edge
    skin_hue=0.3, hl_hue=0.12, rim_hue=0.3,   # skin tone; a lighter shade of it is shine (rim light near the outline)
    grow=0.06, sig=0.07,        # mask growth; the local skin colour's blur
    reline=0.25,      # the outline is redrawn where the removal came this close to it
    tusk_r=0.09,      # a tooth on the silhouette near the mouth leaves, the jaw closes behind it with a disc this wide (radius),
    tusk_min=0.004,   # a tooth at least this big (s^2),
    tooth_l=0.85, tooth_sat=0.3, tooth_hue=0.2,   # tooth-coloured: not much darker than the skin, near-neutral, off its hue,
    tooth_lined=0.6,  # with its own line (or the background) round this share of it
    lash_dark=0.8, lash_min=0.003, lash_max=0.15)   # a lash: a thin tip off a mark, this dark, between these sizes


def _blur(a, sigma):
    """A Gaussian-like blur in float (three box passes, edges clamped)."""
    r = max(1, int(round(sigma * 0.9)))
    for _ in range(3):
        p = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge"); c = p.cumsum(0).cumsum(1); k = 2 * r + 1
        a = (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
    return a


def _smooth_fill(px, w, sigma):
    """Every pixel's colour from the weighted pixels `w` near it (normalized convolution, widening until all are
    reached): the skin's own shading carried across a hole."""
    out = np.zeros_like(px); done = np.zeros(w.shape, bool); s = sigma
    for _ in range(8):
        wt = _blur(w.astype(float), s)
        col = np.dstack([_blur(px[..., i] * w, s) for i in range(3)]) / np.maximum(wt, 1e-9)[..., None]
        take = ~done & (wt > 0.02); out[take] = col[take]; done |= take
        if done.all():
            break
        s *= 2
    out[~done] = np.median(px[w], 0) if w.any() else px[~done]
    return out


def _lum(c):
    return c @ np.array([0.3, 0.59, 0.11])


def _chroma(c):
    return c / np.maximum(_lum(c), 1)[..., None]


def _label(m):
    """Connected pieces of `m` (8 neighbours): each pixel gets its piece's smallest flat index, others -1."""
    H, W = m.shape; big = H * W; lab = np.where(m, np.arange(H * W).reshape(H, W), big)
    while True:
        p = np.pad(lab, 1, constant_values=big); n = lab
        for dy in range(3):
            for dx in range(3):
                n = np.minimum(n, p[dy:dy + H, dx:dx + W])
        n = np.where(m, n, big); n = np.where(m, np.append(n.ravel(), big)[n], big)   # jump to the label's label
        if (n == lab).all():
            return np.where(m, lab, -1)
        lab = n


def _reconstruct(seed, within):
    """The pieces of `within` (8 neighbours) that hold a seed pixel."""
    cur = seed & within
    while True:
        nxt = imageops.grow(cur, 1) & within
        if (nxt == cur).all():
            return cur
        cur = nxt


def _inset(a, n):
    """How far in from the silhouette each pixel of `a` lies (1 = on it; cross and square steps alternate, so the
    distance is near-round), capped at n + 1."""
    d = np.zeros(a.shape, int); cur = a.copy()
    for i in range(1, n + 1):
        d[cur] = i; cur = imageops.erode_cross(cur, 1) if i % 2 else imageops.erode(cur, 1)
    d[cur] = n + 1
    return d


def _disc(r):
    """The offsets (dy, dx) of a disc of radius r."""
    k = int(np.floor(r))
    return [(dy, dx) for dy in range(-k, k + 1) for dx in range(-k, k + 1) if dy * dy + dx * dx <= r * r]


def _morph(m, r, grow):
    """`m` dilated (grow) or eroded by a disc of radius r (outside the array counts as empty)."""
    k = int(np.floor(r)); H, W = m.shape; p = np.pad(m, k); out = np.zeros_like(m) if grow else np.ones_like(m)
    for dy, dx in _disc(r):
        sh = p[k + dy:k + dy + H, k + dx:k + dx + W]
        out = (out | sh) if grow else (out & sh)
    return out


def _closed(m, r):
    """`m` closed with a disc of radius r (gaps and notches narrower than it filled)."""
    k = int(r) + 1
    return _morph(_morph(np.pad(m, k), r, True), r, False)[k:-k, k:-k]


def _opened(m, r):
    """`m` opened with a disc of radius r (spurs narrower than it gone)."""
    return _morph(_morph(m, r, False), r, True)


def _edge_dist(outside, most):
    """How far each pixel lies from the nearest `outside` pixel (Euclidean, between pixel centres; 0 on `outside`),
    capped at most + 1."""
    H, W = outside.shape; k = int(most) + 1; p = np.pad(outside, k); d2 = np.full((H, W), float(k * k))
    for dy, dx in _disc(k):
        if dy or dx:
            hit = p[k + dy:k + dy + H, k + dx:k + dx + W]; d2[hit] = np.minimum(d2[hit], dy * dy + dx * dx)
    d2[outside] = 0
    return np.sqrt(d2)


def _face_areas(fc, shape, off):
    """The feature areas (FEATURES) as {eyes, nose, mouth} masks, each reaching toward the facing side up to the edge,
    and the face unit s (paint px)."""
    F = FEATURES
    e0, e1, m = (np.array(p) * S - np.array(off) for p in (fc["eyes"][0], fc["eyes"][1], fc["mouth"]))
    if e0[0] > e1[0]:
        e0, e1 = e1, e0
    c = (e0 + e1) / 2; s = (np.linalg.norm(e1 - e0) + np.linalg.norm(m - c)) / 2
    yy, xx = np.mgrid[:shape[0], :shape[1]]

    def area(cx, cy, l, r, t, b):
        rx = np.where(xx < cx, l, r) * s; ry = np.where(yy < cy, t, b) * s
        return (np.abs((xx - cx) / rx) ** 4 + np.abs((yy - cy) / ry) ** 4 <= 1) | ((xx < cx) & (np.abs(yy - cy) <= 0.85 * ry))
    n = c + F["nose_at"] * (m - c)
    return dict(eyes=area(*e0, *F["eye"]) | area(*e1, *F["eye"]), nose=area(n[0] - F["nose_dx"] * s, n[1], *F["nose"]),
                mouth=area(m[0] - F["mouth_dx"] * s, m[1], *F["mouth"])), s


def face_zone(fc: dict, shape: tuple, off=(0, 0)) -> tuple:
    """Where the features are: the union of each eye with its brow, the nose and the mouth (FEATURES), each also reaching
    toward the facing side up to the silhouette (on the three-quarter view the far eye, the nose tip and the mouth corner
    sit at the edge). `fc` is the head's face guides (rig px), `off` the paint-canvas corner of the array. Returns
    (mask, face unit s in paint px)."""
    ar, s = _face_areas(fc, shape, off)
    return ar["eyes"] | ar["nose"] | ar["mouth"], s


def tusk_trim(a, px, L, line, mouth, outside, lw, s) -> tuple:
    """Tusks and teeth that stick out past the jaw. A tooth is a piece of near-neutral tooth-coloured pixels (not much
    darker than the local skin colour `L`, off its hue) in the `mouth` area, on the silhouette of the head's shape `a`
    (next to the `outside`), with its own `line` (or the outside) round most of it: a rim light has skin on its inner
    side. With that line the tooth leaves the shape, and the shape is closed again with a disc of radius tusk_r * s
    (the jaw runs on smoothly behind it): what stays out and reaches the outside is the trim. Ears stick out too, but
    they're skin-coloured and away from the mouth. Returns (trim, the rest of the teeth with their line: inside the
    jaw, to be painted over)."""
    F = FEATURES; r = max(2.0, F["tusk_r"] * s); none = np.zeros_like(a)
    sat = (px.max(-1) - px.min(-1)) / np.maximum(px.max(-1), 1)
    tooth = a & mouth & (_lum(px) > F["tooth_l"] * _lum(L)) & (sat < F["tooth_sat"]) & \
        (np.abs(_chroma(px) - _chroma(L)).sum(-1) > F["tooth_hue"])
    if not tooth.any():
        return none, none
    lab = _label(tooth); ids = np.maximum(lab, 0); n = lab.size
    tot = np.bincount(ids[tooth], minlength=n)
    edge = np.bincount(ids[tooth & imageops.grow(outside, lw + 2)], minlength=n)
    # what's around a piece: a tooth has its own line all round (or the background), a rim light has skin on one side
    H, W = a.shape; p = np.pad(lab, 1, constant_values=-1)
    nb = np.max([p[dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)], 0)   # a tooth piece next to each pixel
    rim = (nb >= 0) & ~tooth
    near = np.bincount(nb[rim], minlength=n); lined = np.bincount(nb[rim & (line | outside)], minlength=n)
    ok = (edge > 0) & (tot >= F["tusk_min"] * s * s) & (lined >= F["tooth_lined"] * np.maximum(near, 1))
    teeth = tooth & ok[ids]
    if not teeth.any():
        return none, none
    body = teeth | (imageops.grow(teeth, lw + 1) & line & a)
    gone = a & ~(_closed(a & ~body, r) & a); trim = _reconstruct(imageops.grow(outside, 1) & gone, gone)
    r2 = max(2.0, lw); by = imageops.grow(trim, int(3 * r2) + lw)   # the new edge smoothed: no spur or notch by the cut
    kept = np.where(by, _opened(_closed(a & ~trim, r2) & a, r2), a & ~trim)
    gone = a & ~kept; trim = _reconstruct(imageops.grow(outside, 1) & gone, gone); left = (body | gone) & ~trim
    return trim, _reconstruct(imageops.grow(trim, 1) & left, left)   # only a trimmed tooth's rest


def feature_mask(head: np.ndarray, spec_: dict, fig_px: np.ndarray) -> dict:
    """The face's feature marks on the front head: eyes (whites, iris, lashes), brows, nose line, mouth, teeth and tusks;
    ears, scalp lines, the jaw, the outline and the shading stay. A mark is a piece of strong pixels (much darker than
    the local skin, or far from its colour) touching the face zone and not running on out of it, with its soft edge and
    the eye whites beside it. The outline (dark pixels joined to the silhouette) is never a mark; where a mark runs into
    it, it's cut back to the measured line width. Returns full-canvas arrays: `weight` (0..1, how much each pixel takes
    the new colour; > 0 only on the mask), `new` (skin filled from around the mask: the shading carries through),
    `trim` (tusks past the jaw, tusk_trim, and lashes past the outline), `reline` (0..1, how much the redrawn outline replaces the pixel), `cov` (its
    line coverage), `stub` (pixels beyond it that turn skin), `zone`, `marks`; and `line_col`, `lw`, `box` (the crop)."""
    F = FEATURES; A = head[..., 3] > 127; ys, xs = np.nonzero(A); N = A.shape[0]
    y0, y1, x0, x1 = max(0, ys.min() - 8), min(N, ys.max() + 9), max(0, xs.min() - 8), min(N, xs.max() + 9)
    a = A[y0:y1, x0:x1]; px = fig_px[y0:y1, x0:x1].astype(float)
    tpl = pt.render(spec_, "front", S)["head"][0][y0:y1, x0:x1, 3] > 127   # the head without the ears beyond the template
    near = imageops.grow(tpl, FACE_INSET); core = imageops.erode_cross(a, FACE_INSET) & near
    med = np.median(px[core if core.any() else a], 0)
    lw = line_width(a, px, med); d = _inset(a, 3 * lw + 6); inner = d > lw + 1; ring = a & ~inner
    zone, s = face_zone(spec_["views"]["front"]["shapes"]["head"]["face"], a.shape, (x0, y0)); zone &= near
    sig = max(3.0, F["sig"] * s)
    skin0 = inner & (np.abs(px - med).sum(-1) < 110) & (_lum(px) > 0.6 * _lum(med)) & \
        (np.abs(_chroma(px) - _chroma(med)).sum(-1) < F["skin_hue"])   # a skin tone, lit or shaded
    skin = skin0
    for _ in range(2):   # the local skin colour, then again without the marks it found
        L = _smooth_fill(px, skin, sig)
        ratio = _lum(px) / np.maximum(_lum(L), 1); dist = np.sqrt(((px - L) ** 2).sum(-1))
        strong = inner & ((ratio < F["strong_l"]) | (dist > F["strong_c"]))
        weak = inner & ((ratio < F["weak_l"]) | (dist > F["weak_c"]))
        skin = skin0 & ~weak
    hue = np.abs(_chroma(px) - _chroma(L)).sum(-1)
    shine = (ratio > 1) & ((hue < F["hl_hue"]) | ((hue < F["rim_hue"]) & (d <= 3 * lw + 6)))
    darkish = ratio < F["weak_l"]
    edge = _reconstruct(ring & darkish, darkish & (d <= 2 * lw + 2))   # the outline, a little thicker than measured
    reach = imageops.grow(zone, max(1, int(F["reach"] * s)))
    st = strong & ~shine & ~edge; lab = _label(st); ids = np.maximum(lab, 0)
    tot = np.bincount(ids[st], minlength=lab.size); out = np.bincount(ids[st & ~reach], minlength=lab.size)
    inz = np.bincount(ids[st & zone], minlength=lab.size)
    keep = (inz > 0) & (out <= F["out_max"] * np.maximum(tot, 1))
    kept = st & keep[ids]
    soft_edge = inner & ~edge & (weak | (dist > F["halo_c"]))   # the light halo a sharpened line has goes with it too
    marks = kept | _reconstruct(kept, soft_edge & imageops.grow(kept, max(2, int(round(F["halo"] * s)))))
    white = ((px.max(-1) - px.min(-1)) < F["white_sat"] * np.maximum(px.max(-1), 1)) & (ratio > 0.95) & (_lum(px) > 140)
    marks |= _reconstruct(marks, white & inner & imageops.grow(marks, max(2, int(F["white"] * s))))
    mask = (imageops.grow(marks, max(2, int(round(F["grow"] * s)))) |
            (imageops.grow(marks, 2 * lw + 3) & edge & (d <= 2 * lw + 3))) & inner
    ar, _ = _face_areas(spec_["views"]["front"]["shapes"]["head"]["face"], a.shape, (x0, y0))
    bg = ~a & (px.min(-1) > 222)   # the background around the head (the figure stands on white)
    mouth = imageops.grow(ar["mouth"], max(1, int(F["reach"] * s)))
    trim, rest = tusk_trim(a, px, L, ratio < 0.55, mouth, bg, lw, s)
    mask |= imageops.grow(rest, 1) & a & ~trim   # what's left of a trimmed tooth inside the jaw is painted over
    lined = ring & (ratio < 0.55)
    line_col = np.median(px[lined], 0) if lined.any() else np.array(LINE, float)
    new = _smooth_fill(px, skin & ~mask, sig)
    weight = np.zeros(a.shape); m = mask.copy()
    for _ in range(3):   # feathered toward the face, full strength toward the outline (the old line must not show)
        weight += m / 3; m = imageops.erode_cross(m, 1)
    weight[mask & (d <= lw + 4)] = 1
    # The outline along the face side, redrawn where the removal (or the trim) came near it: the measured width in the
    # head's own line colour, anti-aliased on the inside, over a smoothed distance from the background (so the stubs
    # of removed marks, and teeth or eye whites that sat on the line, go). It fades in and out along the edge.
    # Thin tips past the silhouette keep their own line (an ear's), unless they're all line and come off a removed mark
    # (a lash flicking out past the far eye): those leave the shape like a tusk.
    tips = a & ~trim & ~_opened(a & ~trim, max(2.0, F["tusk_r"] * s)) & ~mouth
    if tips.any():
        lab = _label(tips); ids = np.maximum(lab, 0); n = lab.size
        tot = np.bincount(ids[tips], minlength=n); dk = np.bincount(ids[tips & (ratio < 0.55)], minlength=n)
        by = np.bincount(ids[tips & imageops.grow(mask, lw + 3)], minlength=n)
        lash = tips & ((dk >= F["lash_dark"] * tot) & (by > 0) & (tot >= F["lash_min"] * s * s) &
                       (tot <= (F["lash_max"] * s) ** 2))[ids]
        trim |= lash; tips &= ~lash
    most = 2 * lw + 3; near_change = imageops.grow(mask | trim, most + int(F["reline"] * s)) & reach
    trim |= a & ~trim & ~_opened(a & ~trim, 1.5) & near_change & ~imageops.grow(tips, 2)   # 1-2 px spurs on the redrawn stretch
    a2 = a & ~trim; outside = bg | trim
    ed = _blur(_edge_dist(outside, most + 2), 1)
    cov = np.clip(lw + 1 - ed, 0, 1) * a2
    band = a2 & (ed <= most)
    rw = np.clip(2 * _blur(near_change.astype(float), 2), 0, 1) * band * (1 - np.clip(2 * _blur(tips.astype(float), 1), 0, 1))
    rw[rw < 0.01] = 0   # the blur's rounding dust
    # beyond the line, skin: a removed mark's root, the rest of a tooth, an eye white that sat against the outline
    stub = band & (ed > lw) & (((ratio < F["strong_l"]) & imageops.grow(mask, lw + 2)) | rest |
                               (white & imageops.grow(mask, 2)))

    def full(x):
        o = np.zeros((N, N) + x.shape[2:], x.dtype); o[y0:y1, x0:x1] = x
        return o
    return dict(weight=full(weight), new=full(new), zone=full(zone), marks=full(marks), trim=full(trim),
                reline=full(rw), cov=full(cov), stub=full(stub), line_col=line_col, lw=lw, box=(x0, y0, x1, y1))


def blank_head(parts, spec_, fig_px, prompt, seed, tag):
    """Takes the face's feature marks off the front head (feature_mask): the mask is filled from the skin around it,
    then a light FLUX pass on the mask alone settles it, and the outline is redrawn where the removal came near it (one
    even line, so no mark's stub or gap shows on the silhouette). Everything else (ears, scalp lines, the rest of the
    outline, shading) stays exactly as in `fig_px`. Returns (the blanked RGB, the bool mask of the pixels that changed,
    the bool mask of the tusks and lashes that stick out past the outline: they leave the head's shape, the outline runs across
    the cut). `fig_px` under changed | trim is the removed face."""
    head = parts["head"][0]; fm = feature_mask(head, spec_, fig_px)
    w = fm["weight"]; px = fig_px.astype(float)
    init = np.clip(px * (1 - w[..., None]) + fm["new"] * w[..., None], 0, 255).astype(np.uint8)
    box, _ = rig.head_box({"head": head})
    painted = _head_run(init, box, w, prompt, seed, D_BLANK, tag).astype(float)
    out = px * (1 - w[..., None]) + painted * w[..., None]
    rw, cov = fm["reline"][..., None], fm["cov"][..., None]
    base = np.where(fm["stub"][..., None], fm["new"], out)
    out = out * (1 - rw) + (base * (1 - cov) + fm["line_col"] * cov) * rw
    out = np.clip(np.round(out), 0, 255).astype(np.uint8)
    changed = (w > 0) | (fm["reline"] > 0)
    assert (out[~changed] == fig_px[~changed]).all(), "face removal changed pixels outside its mask"
    return out, changed, fm["trim"]


def complete_pass(order, lay, inits, fig_px, vis, prompt, seed, tag, refs=(), denoise=None):
    """The hidden areas of every part painted on the exploded sheet (`denoise` defaults to D_COMPLETE); the visible
    pixels (`vis`) stay exactly `fig_px`. Returns (the painted sheet, {part: RGBA})."""
    filled = {}
    for n in order:
        rgba = inits[n].copy(); v_ = vis[n] & (rgba[..., 3] > 127)
        rgba[v_, :3] = fig_px[v_]; filled[n] = rgba
    sheet, _ = build_sheet(order, lay, filled)
    hm = np.zeros((SHEET, SHEET), bool)
    for n in order:
        (x0, y0, x1, y1), px, py, w, h = placed(lay, n)
        hid = np.where((inits[n][..., 3] > 127) & ~vis[n], 255, 0).astype(np.uint8)
        hm[py:py + h, px:px + w] |= np.asarray(Image.fromarray(hid[y0:y1, x0:x1]).resize((w, h), Image.NEAREST)) > 0
    hm = np.asarray(Image.fromarray(np.where(hm, 255, 0).astype(np.uint8)).filter(ImageFilter.MaxFilter(7))) > 0
    painted = run_pass(sheet, hm, prompt, seed, denoise or D_COMPLETE, tag, refs)
    out = {}
    for n in order:   # visible pixels stay exactly the figure's; the hidden ones come from the completion
        done = unsheet_one(painted, filled[n], lay, n)
        keep = vis[n] & (inits[n][..., 3] > 127); done[keep, :3] = fig_px[keep]
        out[n] = done
    return painted, out


# ----------------------------------------------------------------------------- cleanup + outline

def clear_white(rgba):
    """Leftover background inside a part (FLUX drew it a little smaller than its template shape): near-white pixels
    connected to the part's edge, plus a 1 px rim, become transparent."""
    c = rgba[..., :3].astype(int); white = (c.min(-1) > 222) & (c.max(-1) - c.min(-1) < 26)
    reach = rgba[..., 3] <= 127
    for _ in range(80):
        g = reach | np.roll(reach, 1, 0) | np.roll(reach, -1, 0) | np.roll(reach, 1, 1) | np.roll(reach, -1, 1)
        new = reach | (g & white)
        if (new == reach).all():
            break
        reach = new
    out = rgba.copy(); gone = reach & (rgba[..., 3] > 127)
    out[gone | (imageops.grow(gone, 1) & (rgba[..., 3] > 127)), 3] = 0
    return out


def main_piece(rgba):
    """Only the part's main connected piece (drops detached strokes such as motion arcs)."""
    a = rgba[..., 3] > 127
    if not a.any():
        return rgba
    ys, xs = np.nonzero(a); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = a[y0:y1, x0:x1]
    blur = np.asarray(Image.fromarray(np.where(sub, 255, 0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(4)), float) * sub
    reach = np.zeros_like(sub); reach[np.unravel_index(np.argmax(blur), sub.shape)] = True
    for _ in range(3000):
        new = (reach | np.roll(reach, 1, 0) | np.roll(reach, -1, 0) | np.roll(reach, 1, 1) | np.roll(reach, -1, 1)) & sub
        if (new == reach).all():
            break
        reach = new
    out = rgba.copy(); drop = np.zeros_like(a); drop[y0:y1, x0:x1] = sub & ~reach; out[drop, 3] = 0
    return out


def outline(rgba, skip=None, w=OUTLINE_W, band=OUTLINE_BAND):
    """Replace the painted silhouette line by one even outline (anti-aliased); none where `skip` is set."""
    a = rgba[..., 3] > 127
    if not a.any():
        return rgba
    ys, xs = np.nonzero(a); y0, y1, x0, x1 = max(0, ys.min() - 4), ys.max() + 5, max(0, xs.min() - 4), xs.max() + 5
    sub = rgba[y0:y1, x0:x1].copy(); A = sub[..., 3] > 127
    core = imageops.erode_cross(A, band)
    if core.sum() < 20:
        core = imageops.erode_cross(A, max(1, band // 2))
    col = sub[..., :3].astype(float); known = core.copy()
    for _ in range(band + 3):   # colours flow outward from the interior over the old line band
        todo = A & ~known
        if not todo.any():
            break
        acc = np.zeros_like(col); cnt = np.zeros(A.shape)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1), (1, -1), (-1, 1)):
            k = np.roll(known, (dy, dx), (0, 1)); c = np.roll(col, (dy, dx), (0, 1))
            acc[k] += c[k]; cnt[k] += 1
        take = todo & (cnt > 0)
        col[take] = acc[take] / cnt[take][:, None]; known |= take
    inner = np.asarray(Image.fromarray(np.where(A, 255, 0).astype(np.uint8)).filter(ImageFilter.MinFilter(2 * int(round(w)) + 1)), float) / 255
    soft = np.asarray(Image.fromarray(((A.astype(float) - inner) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.6)), float) / 255
    k = np.clip(soft, 0, 1)[..., None] * A[..., None]
    if skip is not None:
        sk = np.asarray(Image.fromarray(np.where(skip[y0:y1, x0:x1], 255, 0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), float) / 255
        k = k * (1 - sk[..., None])
    col = col * (1 - k) + np.array(LINE, float) * k
    sub[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    out = rgba.copy(); out[y0:y1, x0:x1] = sub
    return out


def joint_zones(V, parts):
    """Where each part gets no outline: its edge crossing the INTERIOR (shrunk 6 px) of the next part at a joint (the
    parent's end over its child, the shoulder/hip cap over the torso, the chin over the neck), never within 6 px of the
    whole figure's outer silhouette."""
    tm = {n: parts[n][..., 3] > 127 for n in V["order"]}
    N = tm["torso"].shape[0]; yy, xx = np.mgrid[:N, :N] / S
    figure = np.any(list(tm.values()), 0); sil = figure & ~imageops.erode_cross(figure, 6)
    near = lambda j, r: ((xx - j[0]) ** 2 + (yy - j[1]) ** 2) <= r * r
    out = {}
    for n in V["order"]:
        if n == "torso":
            z = np.zeros((N, N), bool)
        elif n == "head":
            z = near(rig.joint(V, "neck"), 30) & imageops.erode_cross(tm["torso"], 6)
        else:
            k, seg = n.split("."); L = V["limbs"][n]
            hw = lambda t0: max([abs(p[1]) for p in L["points"] if abs(p[0] - t0) < 0.3] or [10.0])
            z = np.zeros((N, N), bool)
            if seg != "hand":
                child = f"{k}.lower" if seg == "upper" else f"{k}.hand"
                z |= near(rig.joint(V, L["to"]), 1.4 * hw(1.0)) & imageops.erode_cross(tm[child], 6)
            if seg == "upper":
                z |= near(rig.joint(V, L["from"]), 1.4 * hw(0.0)) & imageops.erode_cross(tm["torso"], 6)
        out[n] = z & ~sil
    return out


def finish(V, raw):
    """Cleanup + even outline for every painted part of one view."""
    clean = {n: main_piece(clear_white(raw[n])) for n in V["order"]}
    zones = joint_zones(V, clean)
    return {n: outline(clean[n], zones[n]) for n in V["order"]}


# ----------------------------------------------------------------------------- candidates

def walk_rig(spec, view):
    """pt.rig_from_spec plus how far the walk sets the shoulders outward: not at all on a cut build (`from.fitted`: the
    pivot sits in the middle of the shoulder ball and the round joint's disc is centred on it), else pp.SHOULDER_OUT."""
    B = pt.rig_from_spec(spec, view)
    B["shoulder_out"] = 0.0 if (spec.get("from") or {}).get("fitted") else pp.SHOULDER_OUT
    return B


def render_previews(d, spec, frames=8):
    """rest_<view>.png and walk_<view>.gif of a candidate folder, from its saved parts."""
    for v in VIEWS:
        order = spec["views"][v]["order"]
        imgs = {n: np.asarray(Image.open(d / "parts" / v / f"{n}.png").convert("RGBA")) for n in order}
        parts = rig.pivots(spec, v, imgs)
        B2, pieces = pt.rig_from(walk_rig(spec, v), parts); B2["rigid"] = (pieces, order)
        walk = [pp.on_bg(pp.render(B2, v, i / frames)) for i in range(frames)]
        imageops.save(walk[0], d / f"walk_{v}.gif", save_all=True, append_images=walk[1:], duration=120, loop=0)
        strip = Image.new("RGB", (pp.PX * frames, pp.PX))   # the Parts editor's pose scrubber
        for i, w in enumerate(walk):
            strip.paste(w, (i * pp.PX, 0))
        imageops.save(strip, d / f"walkstrip_{v}.png")
        rest = pp.on_bg(np.asarray(rig.compose(parts, order).resize((pp.PX, pp.PX), Image.LANCZOS)))
        imageops.save(rest, d / f"rest_{v}.png")


def paint(build: str, n: int = 1, seed: int = 1, face_harvest=None) -> list:
    """n paint candidates for a race build (each = front + back); returns their ids. `face_harvest(cid)` is called for
    each finished candidate whose face guide paints a face ("keyed", "marks"): the paint job passes
    puppet_face.face_from_paint, so the painted face becomes a face candidate of the race (puppet_face.paint)."""
    race, sex = build.split(".", 1)
    spec = pt.load()
    if not spec["views"]["front"]["shapes"]["head"].get("face"):
        raise ValueError("The template has no face guides yet: add them (Template tab / puppet_template.add_face).")
    ramp = skin_ramp(race); P = composed(build); guide = globals()["spec"]().get("face_guide", "keyed")
    rendered = {v: pt.render(spec, v, S) for v in VIEWS}
    lays = {v: layout(rendered[v], spec["views"][v]["order"], spec["views"][v]) for v in VIEWS}
    made = []
    for i in range(n):
        sd = seed + i; cid, d = store.new(out_dir(build), sd); (d / "parts").mkdir()
        try:
            _paint_one(build, d, cid, sd, spec, rendered, lays, ramp, P, guide)
        except Exception as e:
            store.progress(d, 0, 5, "failed", sd, str(e)); raise
        (d / "progress.json").unlink(missing_ok=True)
        if face_harvest and guide in ("keyed", "marks"):
            try:
                face_harvest(cid)
            except Exception as e:
                print(f"face harvest of {build} {cid} failed: {e}")
        made.append(cid)
    return made


def _paint_one(build, d, cid, sd, spec, rendered, lays, ramp, P, guide):
    """One paint candidate (figure + completion pass per view, cleanup, outline, previews), reporting its progress."""
    if True:
        race, sex = build.split(".", 1); man = mannequin(race)
        ref = None; prompts = {}; fit = {}   # the back's completion uses the painted front as reference
        rendered, lays = dict(rendered), dict(lays)   # a race's silhouette is this candidate's own
        step = 0
        for v in VIEWS:
            V = spec["views"][v]; order = V["order"]; parts = rendered[v]
            if man:
                store.progress(d, step, 5, f"fitting the mannequin ({v})", sd)
                parts, inits, fit[v] = from_mannequin(spec, v, parts, ramp, race, guide)
                rendered[v] = parts; lays[v] = layout(parts, order, V)
            else:
                inits = inits_for(spec, v, parts, ramp, guide)
            fprompt = P[v]["figure"]
            step += 1; store.progress(d, step, 5, f"figure pass ({v})", sd)
            fpaint, fig_px = figure_pass(order, inits, fprompt, sd, f"{build}_{cid}_{v}_fig",
                                         [mannequin(race, v)] if man else [ref] if ref else [],
                                         denoise=(D_ART if sex == "unisex" else D_ART_SEX) if man else None)
            fpaint.save(d / f"figure_{v}.png")
            if man and v == "front":
                fig_px, _, trim = blank_head(parts, spec, fig_px, P["blank"], sd, f"{build}_{cid}_blank")
                fig_px = fig_px.copy(); fig_px[trim] = 255   # a tusk past the jaw goes: white, which clear_white takes out
                Image.fromarray(fig_px).save(d / f"figure_{v}.png")
            if v == "front":
                ref = d / "figure_front.png"
            cprompt = P[v]["complete"]
            step += 1; store.progress(d, step, 5, f"hidden ends + cleanup + outline ({v})", sd)
            csheet, raw = complete_pass(order, lays[v], inits, fig_px, owners(parts, order), cprompt, sd,
                                        f"{build}_{cid}_{v}_cmp", [ref])
            csheet.save(d / f"sheet_{v}.png")
            done = finish(V, raw)
            (d / "parts" / v).mkdir(exist_ok=True)
            for name, img in done.items():
                Image.fromarray(img).save(d / "parts" / v / f"{name}.png")
            prompts[v] = {"figure": fprompt, "complete": cprompt}
        store.write_meta(d, "paint", seed=sd, prompts=prompts, params={"face_guide": guide}, build=build,
                         template_edited=spec.get("edited"), template_made=spec.get("made"), **({"fit": fit} if fit else {}))
        (d / "template.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")   # joints/pivots of these parts
        for v in VIEWS:   # the template shapes (the editor's clamp)
            (d / "template" / v).mkdir(parents=True, exist_ok=True)
            for name, (rgba, _, _) in rendered[v].items():
                Image.fromarray(rgba).save(d / "template" / v / f"{name}.png")
        store.progress(d, 5, 5, "walk previews + skin bands", sd)
        render_previews(d, spec)
        bake_bands(build, cid)


def template_for(d) -> dict:
    """The template a candidate was painted on (pivots/joints match its parts); the current one if not stored. A
    painted candidate takes the current template's draw order; a cut keeps the order it was cut with."""
    f = d / "template.json"
    if not f.exists():
        return pt.load()
    spec = pt.checked(json.loads(f.read_text(encoding="utf-8")), f)
    if (spec.get("from") or {}).get("fitted"):   # a cut (puppet_cut.cut): the part on top owns a round joint's disc
        return spec                              # (A11.18), so its parts only fit together in the order they were cut in
    cur = pt.load()   # the draw order is not geometry: always the current template's (same parts), so a reorder applies to old paints
    for v, V in spec["views"].items():
        o = cur["views"].get(v, {}).get("order")
        if o and set(o) == set(V["order"]):
            V["order"] = list(o)
    return spec


def candidates(build):
    d = out_dir(build)
    if not d.exists():
        return []
    out = []
    for c in sorted(store.folders(d), key=lambda p: p.stat().st_ctime):   # oldest first
        meta = store.read_meta(c)
        files = sorted(f.name for f in c.glob("*.*"))
        prog = json.loads((c / "progress.json").read_text(encoding="utf-8")) if (c / "progress.json").exists() else None
        out.append({"id": c.name, "dir": ws.rel(c), "meta": meta, "files": files, "edited": (c / "parts_orig").exists(),
                    "progress": prog, "stamp": int(max((f.stat().st_mtime for f in c.glob("*.*")), default=0))})
    return out


def state(build):
    s = ws.load_state(); p = s["builds"].get(build, {}).get("paint", {})
    spec = pt.load()
    cands = candidates(build)
    for c in cands:   # painted on an older template than the current one (not known while it's still being painted)
        c["stale"] = not c["progress"] and (c["meta"].get("template_edited"), c["meta"].get("template_made")) != (spec.get("edited"), spec.get("made"))
    return {"build": build, "candidates": cands, "approved": p.get("approved")}


def ramp_preview(build):
    """Ramps tab: the build's approved paint (else its newest) assembled in the rest pose, front and back, as transparent
    rig-size (576 px) PNGs, plus skin level maps (R = level, A = skin) measured on both views together, so front and back share
    one set of cel levels."""
    import base64, io
    st = state(build)
    cands = sorted((c for c in st["candidates"] if not c["progress"]), key=lambda c: c["meta"].get("made", 0))
    cid = st["approved"] or (cands[-1]["id"] if cands else None)
    out = {"build": build, "id": cid, "approved": bool(st["approved"]), "facings": {}}
    if not cid:
        return out
    d = out_dir(build) / cid; spec = template_for(d); key = ensure_bands(build, cid)
    url = lambda im: "data:image/png;base64," + base64.b64encode((lambda b: (im.save(b, "PNG"), b.getvalue())[1])(io.BytesIO())).decode()
    for v in VIEWS:
        cv = Image.new("RGBA", (pp.PX * S, pp.PX * S))
        for n in spec["views"][v]["order"]:
            cv.alpha_composite(Image.open(d / "parts" / v / f"{n}.png").convert("RGBA"))
        lv = bands_composite(d, spec, v)
        enc = np.zeros(lv.shape + (4,), np.uint8); enc[..., 0] = np.clip(lv, 0, 255); enc[..., 3] = np.where(lv >= 0, 255, 0)
        out["facings"][v] = {"art": url(cv.resize((pp.PX, pp.PX), Image.LANCZOS)),
                             "levels": url(Image.fromarray(enc).resize((pp.PX, pp.PX), Image.NEAREST)), "key": key}
    return out


# ----------------------------------------------------------------------------- skin bands
# Each part's skin cel levels, worked out once from its paint (workshop.skin_cut) and editable in the Parts editor
# ("Bands"): bands/<view>/<part>.png, R = level (NOT_SKIN = outline, clothes), A = the part's coverage, so parts drawn
# over others hide their bands. The Ramps tab and the Unity export read them. The skin key (the levels' RGB centres,
# measured on both views together) is meta.json "skin_key"; hand-edited bands are listed in "bands_edited" and only
# redone on request (reset_bands).

NOT_SKIN = 255


def _band_key(d, spec, meta):
    if meta.get("skin_key"):
        return meta["skin_key"]
    both = Image.new("RGB", (pp.PX * 2, pp.PX), (255, 255, 255))
    for i, v in enumerate(VIEWS):
        cv = Image.new("RGBA", (pp.PX * S, pp.PX * S))
        for n in spec["views"][v]["order"]:
            cv.alpha_composite(Image.open(d / "parts" / v / f"{n}.png").convert("RGBA"))
        cv = cv.resize((pp.PX, pp.PX), Image.LANCZOS); both.paste(cv, (i * pp.PX, 0), cv)
    key = skin_key(both, palette.palettes_doc().get("rampSize", 5))
    store.update_meta(d, skin_key=key)
    return key


def part_band(spec, view, name, im, key):
    """A part's band image from its paint (RGBA array). The front head is measured with its painted face removed, as
    the export draws it under a face layer."""
    if name == "head" and view == "front":
        im = blank_face(im, rig.face_ellipse(spec, 1.2) & rig.inner_head(im))
    a = im[..., 3] > 127
    rgb = np.full(im.shape[:2] + (3,), 255, np.uint8); rgb[a] = im[a, :3]
    m = skin_mask(rgb) & a
    out = np.zeros(im.shape[:2] + (4,), np.uint8)
    out[..., 0] = np.where(m, skin_cut(rgb, m, key).clip(0, 254), NOT_SKIN); out[..., 3] = np.where(a, 255, 0)
    return out


def bake_bands(build, cid, view=None, names=None, force=False):
    """(Re)make the bands of a candidate's parts (one view / some parts, else all) from their paint; hand-edited ones
    are kept unless force (which also forgets they were edited; all of them = a new skin key too)."""
    d = out_dir(build) / cid; spec = template_for(d); meta = store.read_meta(d)
    if force and view is None and names is None:
        meta.pop("skin_key", None); store.update_meta(d, skin_key=None)
    key = _band_key(d, spec, meta); edited = set(meta.get("bands_edited", [])); done = []
    for v in ([view] if view else VIEWS):
        (d / "bands" / v).mkdir(parents=True, exist_ok=True)
        for n in spec["views"][v]["order"]:
            if names is not None and n not in names:
                continue
            f = d / "bands" / v / f"{n}.png"; hand = f"{v}/{n}" in edited and not force
            if hand and names is None:   # a full rebake leaves hand-edited bands alone; a repaint of the part merges (below)
                continue
            im = np.asarray(Image.open(d / "parts" / v / f"{n}.png").convert("RGBA"))
            band = part_band(spec, v, n, im, key)
            if hand and f.exists():   # repainted: hand levels stay where the pixel was skin and still is; outline, erased
                band = keep_hand_bands(np.asarray(Image.open(f).convert("RGBA")), band)   # and newly painted skin follow the paint
            Image.fromarray(band).save(f)
            done.append(f"{v}/{n}")
    if force and done:
        store.update_meta(d, bands_edited=sorted(edited - set(done)))
    return key


def keep_hand_bands(old, new):
    """`new` bands (from the paint) with the levels of `old` (hand-edited) kept where both call the pixel skin."""
    if old.shape != new.shape:
        return new
    skin = lambda b: (b[..., 3] > 127) & (b[..., 0] != NOT_SKIN)
    keep = skin(old) & skin(new); out = new.copy(); out[..., 0][keep] = old[..., 0][keep]
    return out


def ensure_bands(build, cid):
    """The skin key, after making any band that's missing (candidates painted before bands existed)."""
    d = out_dir(build) / cid; spec = template_for(d)
    for v in VIEWS:
        miss = [n for n in spec["views"][v]["order"] if not (d / "bands" / v / f"{n}.png").exists()]
        if miss:
            bake_bands(build, cid, v, miss)
    return _band_key(d, spec, store.read_meta(d))


def bands_composite(d, spec, view):
    """A view's skin levels in the rest pose (rest-pose canvas, -1 = not skin), from the parts' bands."""
    cv = Image.new("RGBA", (pp.PX * S, pp.PX * S))
    for n in spec["views"][view]["order"]:
        cv.alpha_composite(Image.open(d / "bands" / view / f"{n}.png").convert("RGBA"))
    a = np.asarray(cv)
    return np.where((a[..., 3] > 127) & (a[..., 0] != NOT_SKIN), a[..., 0].astype(np.int16), -1)


def save_bands(build, cid, view, pngs):
    """Hand-edited bands from the Parts editor (part name -> PNG data URL, R = level, A = coverage): only the levels of
    the part's skin pixels change, its coverage and non-skin pixels stay."""
    import base64, io
    d = out_dir(build) / cid; order = set(template_for(d)["views"][view]["order"]); meta = store.read_meta(d)
    for name, data in pngs.items():
        if name not in order:
            raise ValueError(f"Unknown part {name}.")
        new = np.asarray(Image.open(io.BytesIO(base64.b64decode(data.split(",", 1)[-1]))).convert("RGBA"))
        f = d / "bands" / view / f"{name}.png"; old = np.asarray(Image.open(f).convert("RGBA")).copy()
        skin = (old[..., 3] > 127) & (old[..., 0] != NOT_SKIN) & (new[..., 3] > 127)
        old[..., 0][skin] = np.minimum(new[..., 0][skin], len(meta.get("skin_key") or [0] * 5) - 1)
        Image.fromarray(old).save(f)
    store.update_meta(d, bands_edited=sorted(set(meta.get("bands_edited", [])) | {f"{view}/{n}" for n in pngs}))
    return parts_doc(build, cid)


def reset_bands(build, cid, view=None, name=None):
    """Redo bands from the paint, dropping hand edits: one part, or every part (with a new skin key)."""
    bake_bands(build, cid, view if name else None, [name] if name else None, force=True)
    return parts_doc(build, cid)


def approve(build, cid, on=True):
    if on and not (out_dir(build) / cid).exists():
        raise ValueError(f"No paint candidate {cid} for {build}.")
    with ws.edit_state() as s:
        store.pick(s, ("builds", build, "paint", "approved"), cid, on)
    return state(build)


def archive(build, cid):
    """Move a candidate to archive/workshop/paint/<build>/<id> (nothing is deleted)."""
    with store.lock(ws.state_path()):
        if state(build)["approved"] == cid:
            raise ValueError("That's the approved paint. Approve another one first.")
        if not (out_dir(build) / cid).exists():
            raise ValueError(f"No paint candidate {cid}.")
        store.archive(out_dir(build) / cid, config.archive_dir() / "workshop" / "paint" / build / cid)
    return state(build)


# ----------------------------------------------------------------------------- Parts editor

def walk_pose(spec, frames=8, clip="walk"):
    """Per view, per frame, per bone: [p0x, p0y, p1x, p1y, theta] in paint px (the rig's rigid transforms, as the walk
    renders them: rotate by theta about the rest pivot p0, then move p0 to p1). The editor poses its layers with these."""
    k = float(S); out = {}   # the paint is S x the rig
    for v in VIEWS:
        B = walk_rig(spec, v); fr = []
        for i in range(frames):
            T, _ = pp.pose(B, v, i / frames, clip)
            fr.append({b: [round(float(p0[0]) * k, 3), round(float(p0[1]) * k, 3), round(float(p1[0]) * k, 3), round(float(p1[1]) * k, 3),
                           round(float(th), 5)] for b, (p0, p1, th) in T.items()})
        out[v] = fr
    return out


def parts_doc(build, cid):
    """What the Parts editor needs: per view the draw order, part image paths, template shapes (for the clamp), the skin
    bands (made first if missing) with the skin key and which bands were edited by hand."""
    d = out_dir(build) / cid
    if not d.exists():
        raise ValueError(f"No paint candidate {cid} for {build}.")
    key = ensure_bands(build, cid); meta = store.read_meta(d)
    spec = template_for(d); tdir = d / "template" if (d / "template").exists() else pt.out_dir()
    views = {}
    for v in VIEWS:
        order = spec["views"][v]["order"]
        views[v] = {"order": order, "parts": {n: ws.rel(d / "parts" / v / f"{n}.png") for n in order},
                    "template": {n: ws.rel(tdir / v / f"{n}.png") for n in order if (tdir / v / f"{n}.png").exists()},
                    "bands": {n: ws.rel(d / "bands" / v / f"{n}.png") for n in order}}
    stamp = int(max((f.stat().st_mtime for sub in ("parts", "bands") for f in (d / sub).rglob("*.png")), default=0))
    return {"build": build, "id": cid, "dir": ws.rel(d), "views": views, "stamp": stamp, "pose": walk_pose(spec),
            "edited": (d / "parts_orig").exists(), "files": sorted(f.name for f in d.glob("*.*")),
            "skinKey": key, "bandsEdited": meta.get("bands_edited", [])}


def save_parts(build, cid, view, pngs):
    """Write edited part images (name -> PNG bytes, rest-pose canvas RGBA); the first edit keeps the originals in parts_orig/."""
    import base64, io
    d = out_dir(build) / cid
    if view not in VIEWS or not d.exists():
        raise ValueError("Unknown candidate or view.")
    order = set(template_for(d)["views"][view]["order"])
    if not (d / "parts_orig").exists():
        shutil.copytree(d / "parts", d / "parts_orig")
    for name, data in pngs.items():
        if name not in order:
            raise ValueError(f"Unknown part {name}.")
        raw = base64.b64decode(data.split(",", 1)[-1]) if isinstance(data, str) else data
        im = Image.open(io.BytesIO(raw)).convert("RGBA")
        if im.size != (pp.PX * S, pp.PX * S):
            raise ValueError(f"{name}: expected {pp.PX * S} px, got {im.size}.")
        im.save(d / "parts" / view / f"{name}.png")
    bake_bands(build, cid, view, list(pngs))   # the bands follow the paint (hand-edited levels stay where it's still skin)
    return parts_doc(build, cid)


def revert_parts(build, cid):
    """Back to the painted originals (undo every editor save)."""
    d = out_dir(build) / cid
    if (d / "parts_orig").exists():
        shutil.rmtree(d / "parts"); shutil.move(str(d / "parts_orig"), str(d / "parts"))
    bake_bands(build, cid, force=True)   # band edits go too
    render_previews(d, template_for(d))
    return parts_doc(build, cid)


def preview(build, cid):
    d = out_dir(build) / cid
    render_previews(d, template_for(d))
    return parts_doc(build, cid)


def fix_region(build, cid, view, part, mask, prompt="", seed=3, denoise=0.75):
    """AI fix (Parts editor): FLUX repaints the marked area of one part in context. The part is drawn on top of the
    assembled figure (so its hidden ends show), the mask (PNG data URL or bytes, part canvas = rest pose, white = fix)
    is clamped to the part's template shape, and only those pixels change (feathered)."""
    import base64, io
    d = out_dir(build) / cid; spec = template_for(d); V = spec["views"][view]
    if part not in V["order"]:
        raise ValueError(f"Unknown part {part}.")
    imgs = {n: np.asarray(Image.open(d / "parts" / view / f"{n}.png").convert("RGBA")) for n in V["order"]}
    raw = base64.b64decode(mask.split(",", 1)[-1]) if isinstance(mask, str) else mask
    mi = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA").resize(imgs[part].shape[1::-1]))
    # the editor sends a coloured mark on transparency (alpha = marked); an opaque mask is white = marked
    m = mi[..., 3] > 127 if mi[..., 3].min() < 255 else mi[..., :3].mean(-1) > 127
    shape = imgs[part][..., 3] > 127
    tpl = d / "template" / view / f"{part}.png"
    if tpl.exists():   # the part may grow back into its template shape (gaps), never past it
        shape |= np.asarray(Image.open(tpl))[..., 3] > 127
    m &= shape
    if not m.any():
        raise ValueError("The marked area doesn't touch the part.")
    N = imgs[part].shape[0]
    comp = Image.new("RGBA", (N, N), (255, 255, 255, 255))
    for n in V["order"]:
        comp.alpha_composite(Image.fromarray(imgs[n]))
    comp.alpha_composite(Image.fromarray(imgs[part]))
    ys, xs = np.nonzero(m); cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    side = int(min(N, max(256, 2.5 * max(xs.max() - xs.min(), ys.max() - ys.min()))))
    x0 = int(np.clip(cx - side // 2, 0, N - side)); y0 = int(np.clip(cy - side // 2, 0, N - side))
    box = (x0, y0, x0 + side, y0 + side)
    init = comp.convert("RGB").crop(box).resize((SHEET, SHEET), Image.LANCZOS)
    mk = Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).crop(box).resize((SHEET, SHEET), Image.NEAREST)
    text = f"{composed(build)['fix']} {prompt}".strip()
    out = run_pass(init, np.asarray(mk.filter(ImageFilter.MaxFilter(3))) > 0, text, seed, denoise, f"{build}_{cid}_{view}_{part}_fix")
    patch = np.asarray(out.resize((side, side), Image.LANCZOS)).astype(float)
    if not (d / "parts_orig").exists():
        shutil.copytree(d / "parts", d / "parts_orig")
    new = imgs[part].copy()
    feather = np.asarray(Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)), float) / 255
    f_ = (feather * m)[y0:y0 + side, x0:x0 + side][..., None]   # soft edge inside the marked area only
    region = new[y0:y0 + side, x0:x0 + side, :3].astype(float)
    new[y0:y0 + side, x0:x0 + side, :3] = np.clip(region * (1 - f_) + patch * f_, 0, 255).astype(np.uint8)
    new[..., 3] = np.where(m, 255, new[..., 3])          # filled gaps become part of the part
    Image.fromarray(new).save(d / "parts" / view / f"{part}.png")
    bake_bands(build, cid, view, [part])
    render_previews(d, spec)
    return parts_doc(build, cid)["stamp"]


# ----------------------------------------------------------------------------- Studio job kinds (hdart.core.jobs)

@jobs.kind("paint_preview", gpu=False)   # walk re-render
def _job_preview(a):
    return preview(a["build"], a["id"])["stamp"]


@jobs.kind("paint_fix")   # Parts editor: repaint a region
def _job_fix(a):
    return fix_region(a["build"], a["id"], a["view"], a["part"], a["mask"], a.get("prompt", ""), int(a.get("seed", 3)))
