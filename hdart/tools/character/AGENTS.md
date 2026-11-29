# AGENTS.md: `hdart/tools/character/` (Character Workshop)

Pages `/workshop` and `/editor` (`studio/workshop.html`); ops `character.*` in `character_api.py`. Package rules:
`../../AGENTS.md`.

| Module | What |
|---|---|
| `workshop` | shared core: `ai_dir()` (`<data>/sprites/ai`), `workshop.json` (`load_state()`, `edit_state()`), style prompts, page images. |
| `rig` | rig space: `PX`, `S`, `N`, joints, pivots, waist, compose, head/figure boxes, face ellipse (also used by items and the puppet export). |
| `races` | Races tab: `races.json`, the unisex mannequin, the male / female figures and their backs, the figure **looks** (`looks`: other art styles for a front, one from a Limner portrait as the reference image; `gen_lineup` queues the cast per look), the lineup, ramp preview; job `race`. |
| `puppet` | the old detection puppet (kept for reference, `tests/test_puppet.py`) and the marionette walk; job `puppet`. |
| `puppet_template` | the rig template (`specs/puppet_template.json`); jobs `tpl`, `tpl_measure`. |
| `puppet_paint` | Paint, Parts, AI fix, skin bands; jobs `paint_fix`, `paint_preview`. |
| `puppet_face` | hair and faces; the `paint` job (paint, then face harvest), `face_gen`. |
| `mannequin_fit` | the template fitted onto the approved mannequin, bone by bone (the older `paint_from_mannequin` route). |
| `cut_bench` | `hdart cut-bench [build ...] [--out] [--views] [--figure]`: the cut's CPU half (fit, landmarks, owners, parts put back together) on approved figures, as a sheet per build + `scores.json`; reads the data, writes only its output folder. Run it before and after any change to the fit or the labels (about 40 s per view). |
| `puppet_cut` | an approved figure cut into a paint candidate where it stands: the rig fitted to the figure (its own `template.json`; the fit starts from the figure's proportions, `landmarks`: neck, crotch, ankles, so chibi and tall figures both work), hidden ends painted; job `cut`. |

Import order (no cycles): `workshop` / `rig` / `races` → `puppet` → `puppet_template` → `puppet_paint` →
`puppet_face` / `puppet_cut`.

Two routes to a paint candidate (`sprites/ai/paint/<build>/<id>/`, same layout): **cut** (`puppet_cut.cut`, male and
female: the approved figure is the art, its `template.json` holds the joints fitted to it, `from.fitted` set) and
**paint** (`puppet_paint.paint`: FLUX paints the shared Template). Everything after (editor, bands, faces, items,
export) reads the candidate's own `template.json` through `puppet_paint.template_for`, never the base Template's joints. Rest-pose canvas: 576 rig px / 1152 paint px, figure at `puppet.PAD`.
