"""Cut bench: a before/after sheet of the puppet cut's fit and labels, on the CPU (never ComfyUI, never `puppet_cut.cut`).

`bench()` runs `puppet_cut.cut_view` on the approved figures of builds (or one image) and writes, per build, one sheet
PNG (per view: the figure, the cut overlay with the round joints' discs, the overlay with the landmarks, the parts put
back together, a posed walk frame and an arm raise from the parts with flat caps) plus
`scores.json`. Where Eric saved joints for the figure (the joint check), `joint_check` says how far each fitted joint is
from his, per view. Reads the data (`HD_DATA`), writes only into `out`. CLI: `hdart cut-bench`."""
import datetime
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from hdart.core import config
from hdart.tools.character import puppet_cut as pc, puppet_template as pt, races, rig, workshop as ws

TILE = 420
LM_COLOURS = {"neck": (0, 0, 255), "crotch": (255, 0, 0), "ankles": (0, 160, 0), "armpits": (230, 0, 230),
              "shoulders": (255, 140, 0), "hips": (0, 190, 210), "waist": (120, 0, 200), "spine": (255, 60, 60)}


def default_out() -> Path:
    return config.data_dir() / "work" / "review" / f"{datetime.date.today().isoformat()}-cut-bench"


def approved_builds() -> list:
    """Builds with an approved front and back figure on disk (the unisex mannequins are not cut)."""
    s = ws.load_state(); out = []
    for b in s["builds"]:
        if b.endswith(".unisex"):
            continue
        fs = [races.approved(s, b, v) for v in ("front", "back")]
        if all(f and (ws.ai_dir() / f).exists() for f in fs):
            out.append(b)
    return out


def _point(p):
    return None if p is None else [round(float(p[0]), 1), round(float(p[1]), 1)]


def _landmarks(fg) -> dict:
    lm = pc.landmarks(fg); out = {}
    for k, v in lm.items():
        if isinstance(v, list):   # ankles, armpits, shoulders, hips, waist ([left, right]), spine (points)
            out[k] = [_point(q) for q in v]
        elif isinstance(v, (tuple, list, np.ndarray)) and len(v) == 2:
            out[k] = _point(v)
        else:
            out[k] = v if isinstance(v, (int, float, str, type(None))) else float(v)
    return out


def _draw_landmarks(im: Image.Image, lm: dict) -> Image.Image:
    im = im.convert("RGB"); d = ImageDraw.Draw(im)
    spine = [p for p in lm.get("spine") or [] if p]
    if len(spine) > 1:
        d.line([tuple(p) for p in spine], fill=LM_COLOURS["spine"], width=3)
    w = lm.get("waist") or []
    if len(w) == 2 and all(w):
        d.line([tuple(w[0]), tuple(w[1])], fill=LM_COLOURS["waist"], width=3)
    marks = [("neck", lm.get("neck")), ("crotch", lm.get("crotch"))] + [("ankles", a) for a in lm.get("ankles") or []]
    for k, p in marks:
        if p:
            x, y = p; d.line([(x - 40, y), (x + 40, y)], fill=LM_COLOURS[k], width=3)
            d.line([(x, y - 10), (x, y + 10)], fill=LM_COLOURS[k], width=3)
    for k in ("armpits", "shoulders", "hips"):   # small crosses
        for p in lm.get(k) or []:
            if p:
                x, y = p; d.line([(x - 10, y), (x + 10, y)], fill=LM_COLOURS[k], width=3)
                d.line([(x, y - 10), (x, y + 10)], fill=LM_COLOURS[k], width=3)
    return im


def _rebuilt(c: pc.Cut) -> Image.Image:
    """The parts put back together: each part's own pixels, in the figure's colours; what no part shows is red."""
    im = np.full_like(c.rgb, 255); got = np.zeros(c.fg.shape, bool)
    for n in c.V["order"]:
        im[c.own[n]] = c.rgb[c.own[n]]; got |= c.own[n]
    im[c.fg & ~got] = (255, 0, 0)
    return Image.fromarray(im)


def rig_check(c: pc.Cut, lm: dict) -> dict:
    """Where the torso's joints sit against the figure's anatomy (the A11.13 check), per side [left, right] in the image:
    a shoulder pivot's `up` (how far above the armpit, in shoulder-top-to-armpit distances: in the ball from 1/3 up),
    `out` (px beside the armpit's column, + away from the spine) and `inside` (on the body); a hip pivot's `off` (px off
    the crease from the crotch to the outer hip point) and `t` (0 at the crotch, 1 at the hip point). None where the
    figure doesn't show the landmark."""
    J = lambda n: rig.joint(c.V, n) * rig.S; body = c.body if c.body is not None else c.fg; out = {"shoulders": [], "hips": []}
    for kind, pre, lm_k in (("shoulders", "arm", "armpits"), ("hips", "leg", None)):
        ks = sorted((k for k in c.V["joints"] if k.startswith(pre)), key=lambda k: c.V["joints"][k]["pivot"][0])
        for side, k in enumerate(ks):
            p = J(f"{k}.pivot"); r = None
            if kind == "shoulders":
                s, a = (lm.get("shoulders") or [None, None])[side], (lm.get("armpits") or [None, None])[side]
                if s and a and a[1] > s[1]:
                    H, W = body.shape; x, y = int(round(p[0])), int(round(p[1]))
                    r = {"up": round((a[1] - p[1]) / (a[1] - s[1]), 2), "out": round(float((p[0] - a[0]) * (1 if side else -1)), 1),
                         "inside": bool(0 <= x < W and 0 <= y < H and body[y, x])}
            else:
                cr, h = lm.get("crotch"), (lm.get("hips") or [None, None])[side]
                if cr and h:
                    q, z = complex(*cr), complex(*h) - complex(*cr); t = ((complex(*p) - q) * np.conj(z)).real / max(abs(z) ** 2, 1e-9)
                    d = abs(complex(*p) - (q + np.clip(t, 0, 1) * z))
                    r = {"off": round(float(d), 1), "t": round(float(t), 2)}
            out[kind].append(r)
    return out


def _tile(im: Image.Image, box, label: str) -> Image.Image:
    im = im.convert("RGB").crop(box); im.thumbnail((TILE, TILE))
    t = Image.new("RGB", (TILE, TILE + 18), "white"); t.paste(im, ((TILE - im.width) // 2, 18))
    ImageDraw.Draw(t).text((4, 3), label, fill="black")
    return t


def joint_check(V: dict, joints: dict) -> dict:
    """How far the fit's joints (V, the build's view) are from Eric's (saved by the joint check): {joint: canvas px},
    plus "mean" and "max" (and "worst", its joint). The automatic fit scored against the human."""
    a, b = pc.joints_of(V), pc.merged_joints(V, joints); d = {}
    for k in sorted(a):
        for j in (pc.LIMB_JOINTS if isinstance(a[k], dict) else (None,)):
            p, q = (a[k][j], b[k][j]) if j else (a[k], b[k])
            d[f"{k}.{j}" if j else k] = round(float(np.hypot(p[0] - q[0], p[1] - q[1]) * rig.S), 1)
    worst = max(d, key=d.get)
    return {"px": d, "mean": round(float(np.mean(list(d.values()))), 1), "max": d[worst], "worst": worst}


def _discs(im: Image.Image, V: dict) -> Image.Image:
    """The round joints' discs (V["discs"], rig px) drawn on a canvas-size image."""
    d = ImageDraw.Draw(im)
    for dk in (V.get("discs") or {}).values():
        x, y, R = dk["c"][0] * rig.S, dk["c"][1] * rig.S, dk["R"] * rig.S
        d.ellipse([x - R, y - R, x + R, y + R], outline=(255, 0, 255), width=2)
    return im


def raised(c: pc.Cut, spec: dict, deg: float = 70) -> Image.Image:
    """A frame with both arms turned `deg` outward about their shoulders from the walk's hang (rig px, the previews'
    grey), from the parts before FLUX (puppet_cut.flat_parts): what a raised arm does to the shoulder."""
    import copy, math
    from hdart.tools.character import puppet as pp
    one = copy.deepcopy(spec); one["views"] = {c.view: c.V}; order = c.V["order"]
    one["from"] = {**(one.get("from") or {}), "fitted": True}   # posed as a cut build (no outward shoulder shift)
    B, pieces = pt.rig_from(pt.rig_from_spec(one, c.view), rig.pivots(one, c.view, pc.flat_parts(c)))
    T, _ = pp.pose(B, c.view, 0.0, "idle"); T = dict(T)
    for k in ("armA", "armB"):
        sh0, sh, th = T[f"{k}.upper"]; d = -math.radians(deg) * (1 if sh0[0] > B["J"]["pelvis"][0] else -1)
        Rm = np.array([[math.cos(d), -math.sin(d)], [math.sin(d), math.cos(d)]]); T[f"{k}.upper"] = (sh0, sh, th + d)
        for seg in ("lower", "hand"):
            p0, p1, t2 = T[f"{k}.{seg}"]; T[f"{k}.{seg}"] = (p0, sh + Rm @ (p1 - sh), t2 + d)
    canvas = np.zeros((pp.PX, pp.PX, 4), np.uint8)
    for n in order:
        p0, p1, th = T[n]; pp.draw_rigid(canvas, pieces[n][0], p0, p1, th)
    return pp.on_bg(canvas)


def _posed_tile(c: pc.Cut, spec: dict, box) -> Image.Image:
    """The walk's widest frame and an arm raise side by side, cropped to the figure: the round joints at work."""
    b = tuple(int(v / rig.S) for v in box); a, r = pc.posed(c, spec, 0.0).convert("RGB").crop(b), raised(c, spec).convert("RGB").crop(b)
    im = Image.new("RGB", (a.width + r.width, max(a.height, r.height)), "white"); im.paste(a, (0, 0)); im.paste(r, (a.width, 0))
    return _tile(im, (0, 0, im.width, im.height), "posed (CPU): walk, arms raised 70 deg")


def _joint_box(c: pc.Cut, k: str) -> tuple:
    """(pivot canvas complex, half-size px) of the square shown for root joint k: about its upper bone's length."""
    p = complex(*(rig.joint(c.V, f"{k}.pivot") * rig.S)); m = complex(*(rig.joint(c.V, f"{k}.mid") * rig.S))
    return p, int(np.clip(abs(m - p), 60, 110))


def joint_tiles(c: pc.Cut, spec: dict, label: str = "", z: int = 220) -> Image.Image:
    """One row per view of the root joints that matter for ownership, enlarged: every far shoulder (the arm drawn
    under the torso) and both hips, each the rest overlay with borders, the walk's two widest frames (0, 0.5) and, at a
    shoulder, the 70 deg arm raise (CPU, flat caps). The before / after material of a cut change (before_after)."""
    order = c.V["order"]; ti = order.index("torso"); ov = pc.overlay(c, borders=True)
    frames = [pc.posed(c, spec, 0.0), pc.posed(c, spec, 0.5)]; up = raised(c, spec)
    ks = [k for k in ("armA", "armB") if order.index(f"{k}.upper") < ti] + ["legA", "legB"]; tiles = []
    for k in ks:
        p, h = _joint_box(c, k); S = rig.S
        ims = [ov.crop((int(p.real - h), int(p.imag - h), int(p.real + h), int(p.imag + h)))]
        for f in frames + ([up] if k.startswith("arm") else []):
            ims.append(f.convert("RGB").crop((int(p.real / S - h / S), int(p.imag / S - h / S), int(p.real / S + h / S), int(p.imag / S + h / S))))
        row = Image.new("RGB", (len(ims) * (z + 4), z + 16), "white"); d = ImageDraw.Draw(row)
        for i, im in enumerate(ims):
            row.paste(im.convert("RGB").resize((z, z), Image.NEAREST), (i * (z + 4), 16))
        d.text((2, 2), f"{k} ({'far shoulder' if k.startswith('arm') else 'hip, ' + ('on top' if order.index(f'{k}.upper') > ti else 'under')}):"
               " rest | walk 0 | walk 0.5" + (" | raised 70" if k.startswith("arm") else ""), fill="black")
        tiles.append(row)
    W = sum(t.width for t in tiles) + 12 * (len(tiles) - 1); out = Image.new("RGB", (W, z + 34), "white"); x = 0
    for t in tiles:
        out.paste(t, (x, 18)); x += t.width + 12
    ImageDraw.Draw(out).text((2, 2), label, fill="black")
    return out


def before_after(before, after, out) -> str:
    """One sheet from two bench runs (joint_tiles' joints_<name>_<view>.png in both folders): per view, before above
    after. Returns its path."""
    before, after = Path(before), Path(after); rows = []
    for f in sorted(before.glob("joints_*.png")):
        if (after / f.name).exists():
            a, b = Image.open(f).convert("RGB"), Image.open(after / f.name).convert("RGB")
            pair = Image.new("RGB", (max(a.width, b.width) + 60, a.height + b.height + 6), "white")
            pair.paste(a, (60, 0)); pair.paste(b, (60, a.height + 6)); d = ImageDraw.Draw(pair)
            d.text((2, a.height // 2), "before", fill="black"); d.text((2, a.height + 6 + b.height // 2), "after", fill=(0, 110, 0))
            rows.append(pair)
    if not rows:
        raise ValueError(f"no joints_*.png in both {before} and {after}")
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 20 * (len(rows) - 1)), (235, 235, 235)); y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height + 20
    sheet.save(out); return str(out)


def bench_view(spec: dict, view: str, img: Image.Image, height: float = 1.0, label: str = "", saved: dict | None = None,
               cut: pc.Cut | None = None, proposal: dict | None = None) -> tuple:
    """(tiles, scores dict, the Cut) of one view: CPU only. `saved`: Eric's joints for this figure (puppet_cut.saved_joints):
    the fit is scored against them too (joint_check). `cut`: an already made cut of it (the kept proposal, bench's
    `kept`), else the fit runs; `proposal`: the kept fit that cut was made from (its joints as fitted are what
    joint_check compares, and its fits / rig_from are reported: the cut has its joints moved and no fits)."""
    t = time.time(); c = cut or pc.cut_view(spec, view, img, height); secs = time.time() - t
    lm = _landmarks(c.body if c.body is not None else c.fg); ov = _discs(pc.overlay(c), c.V)   # as the fit saw the figure
    out = c.extras.get("left_out", 0)
    ys, xs = np.nonzero(c.fg); pad = 20
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad, ys.max() + pad)
    low = {n: s for n, s in c.scores.items() if s < pc.FLAG}
    jm = pc.joint_miss(c)   # shoulders and hips left out of the worst: their border is a disc's rim, not a line
    miss = {j: v for j, v in jm.items() if v is not None and not j.endswith(".pivot")}
    worst = max(miss, key=miss.get) if miss else None
    tiles = [_tile(Image.fromarray(c.rgb), box, f"{label} {view}: figure"),
             _tile(ov, box, f"cut (low: {', '.join(low) or 'none'})" + (f", hair left out of the fit: {out} px" if out else "")),
             _tile(_draw_landmarks(ov, lm), box, "neck blue, crotch/spine red, ankle green, armpit pink, shoulder orange, hip cyan"),
             _tile(_rebuilt(c), box, f"rebuilt (red = lost {pc.rebuilt_error(c):.3f})"
                   + (f", border off joint: {worst} {miss[worst]:.0f} px" if worst else "")),
             _posed_tile(c, spec, box)]
    scores = {"scores": c.scores, "low": low, "rebuilt_error": round(pc.rebuilt_error(c), 4), "joint_miss": jm,
              "landmarks": lm, "rig": rig_check(c, lm),
              "rig_from": proposal.get("how", {}) if proposal else getattr(c.fits.get("torso"), "how", {}),   # per torso joint: measured, (top) mirrored or fit
              "discs": c.V.get("discs"),   # the round joints (rig px): centre, radius, the part on top and under
              "joints": {k: [round(float(v), 1) for v in rig.joint(c.V, k) * rig.S]
                         for k in ["neck", "pelvis", "crotch"] + [f"{l}.pivot" for l in sorted({n.split(".")[0] for n in c.V["limbs"]})]},
              "figure_check": {k: v for k, v in c.extras.items() if k != "blobs"},
              "seconds": round(secs, 1),
              "fits": ({n: {k: round(v, 2) for k, v in f.items()} for n, f in (proposal.get("fits") or {}).items()} if proposal
                       else {n: {"s_len": round(f.s_len, 2), "s_wid": round(f.s_wid, 2)} for n, f in c.fits.items()})}
    if saved:   # the fit as fitted against Eric's: the cut made with his joints is 0 against them
        scores["joint_check"] = {**joint_check(proposal["V"] if proposal else c.V, saved["joints"]), "moved": saved.get("moved", []), "saved": saved.get("saved")}
    return tiles, scores, c


def _sheet(rows: list) -> Image.Image:
    sheet = Image.new("RGB", (max(len(r) for r in rows) * TILE, len(rows) * (TILE + 18)), "white")
    for r, tiles in enumerate(rows):
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * TILE, r * (TILE + 18)))
    return sheet


def bench(builds=None, out=None, views=("front", "back"), figure=None, kept: bool = False) -> dict:
    """Bench the cut of `builds` (default: every build with approved front and back figures), or of the image `figure`
    as a front view. `kept`: cut each build's view on its kept proposal with Eric's saved joints, as cut() would (no
    fit, nothing written to the data; a view without a kept proposal is skipped). Every view also gets
    joints_<name>_<view>.png (joint_tiles; before_after puts two runs side by side). Returns {"out": dir, "sheets":
    {name: path}, "scores": {name: {view: scores}}}; also written as scores.json."""
    out = Path(out) if out else default_out(); out.mkdir(parents=True, exist_ok=True)
    spec = pt.load(); sheets = {}; scores = {}
    if figure:
        jobs = [(Path(figure).stem, {"front": Path(figure)}, 1.0)]
        views = ("front",)
    else:
        docs = races.races_doc()["races"]; jobs = []
        for b in (builds or approved_builds()):
            src = pc.figures(b); race = b.split(".", 1)[0]
            jobs.append((b, src, float(docs[race].get("height", 1.0))))
    st = None if figure else ws.load_state()
    for name, src, height in jobs:
        rows = []; scores[name] = {}
        for v in views:
            sv = None if figure else pc.saved_joints(name, v, st)   # Eric's joints for this very figure file
            c = p = None
            if kept and not figure:
                p = pc.proposal_for(spec, v, src[v], height)
                if p is None:
                    print(f"{name} {v}: no kept proposal, skipped"); continue
                t = time.time(); c, _ = pc.view_cut(spec, v, src[v], height, sv["joints"] if sv else None, p)
                print(f"{name} {v}: cut on the kept fit in {time.time() - t:.1f}s", flush=True)
            tiles, sc, c = bench_view(spec, v, Image.open(src[v]), height, name, sv, c, p)
            rows.append(tiles); scores[name][v] = sc
            t = time.time(); joint_tiles(c, spec, f"{name} {v}").save(out / f"joints_{name}_{v}.png")
            sc["joint_tiles_s"] = round(time.time() - t, 1)
        if not rows:
            continue
        sheets[name] = str(out / f"{name}.png"); _sheet(rows).save(sheets[name])
    (out / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    return {"out": str(out), "sheets": sheets, "scores": scores}
