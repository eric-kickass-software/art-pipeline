"""Cut bench: a before/after sheet of the puppet cut's fit and labels, on the CPU (never ComfyUI, never `puppet_cut.cut`).

`bench()` runs `puppet_cut.cut_view` on the approved figures of builds (or one image) and writes, per build, one sheet
PNG (per view: the figure, the cut overlay, the overlay with the landmarks, the parts put back together) plus
`scores.json`. Reads the data (`HD_DATA`), writes only into `out`. CLI: `hdart cut-bench`."""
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


def _tile(im: Image.Image, box, label: str) -> Image.Image:
    im = im.convert("RGB").crop(box); im.thumbnail((TILE, TILE))
    t = Image.new("RGB", (TILE, TILE + 18), "white"); t.paste(im, ((TILE - im.width) // 2, 18))
    ImageDraw.Draw(t).text((4, 3), label, fill="black")
    return t


def bench_view(spec: dict, view: str, img: Image.Image, height: float = 1.0, label: str = "") -> tuple:
    """(tiles, scores dict) of one view: CPU only."""
    t = time.time(); c = pc.cut_view(spec, view, img, height); secs = time.time() - t
    lm = _landmarks(c.body if c.body is not None else c.fg); ov = pc.overlay(c)   # as the fit saw the figure
    out = c.extras.get("left_out", 0)
    ys, xs = np.nonzero(c.fg); pad = 20
    box = (max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad, ys.max() + pad)
    low = {n: s for n, s in c.scores.items() if s < pc.FLAG}
    jm = pc.joint_miss(c)   # shoulders left out of the worst: their border is round, not a line
    miss = {j: v for j, v in jm.items() if v is not None and not (j.startswith("arm") and j.endswith(".pivot"))}
    worst = max(miss, key=miss.get) if miss else None
    tiles = [_tile(Image.fromarray(c.rgb), box, f"{label} {view}: figure"),
             _tile(ov, box, f"cut (low: {', '.join(low) or 'none'})" + (f", hair left out of the fit: {out} px" if out else "")),
             _tile(_draw_landmarks(ov, lm), box, "neck blue, crotch/spine red, ankle green, armpit pink, shoulder orange, hip cyan"),
             _tile(_rebuilt(c), box, f"rebuilt (red = lost {pc.rebuilt_error(c):.3f})"
                   + (f", border off joint: {worst} {miss[worst]:.0f} px" if worst else ""))]
    scores = {"scores": c.scores, "low": low, "rebuilt_error": round(pc.rebuilt_error(c), 4), "joint_miss": jm,
              "landmarks": lm,
              "figure_check": {k: v for k, v in c.extras.items() if k != "blobs"},
              "seconds": round(secs, 1),
              "fits": {n: {"s_len": round(f.s_len, 2), "s_wid": round(f.s_wid, 2)} for n, f in c.fits.items()}}
    return tiles, scores


def _sheet(rows: list) -> Image.Image:
    sheet = Image.new("RGB", (4 * TILE, len(rows) * (TILE + 18)), "white")
    for r, tiles in enumerate(rows):
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * TILE, r * (TILE + 18)))
    return sheet


def bench(builds=None, out=None, views=("front", "back"), figure=None) -> dict:
    """Bench the cut of `builds` (default: every build with approved front and back figures), or of the image `figure`
    as a front view. Returns {"out": dir, "sheets": {name: path}, "scores": {name: {view: scores}}}; also written as
    scores.json."""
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
    for name, src, height in jobs:
        rows = []; scores[name] = {}
        for v in views:
            tiles, sc = bench_view(spec, v, Image.open(src[v]), height, name)
            rows.append(tiles); scores[name][v] = sc
        sheets[name] = str(out / f"{name}.png"); _sheet(rows).save(sheets[name])
    (out / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")
    return {"out": str(out), "sheets": sheets, "scores": scores}
