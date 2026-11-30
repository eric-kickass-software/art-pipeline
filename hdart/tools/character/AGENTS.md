# AGENTS.md: `hdart/tools/character/` (Character Workshop)

Pages `/workshop` and `/editor` (`studio/workshop.html`); ops `character.*` in `character_api.py`. Package rules:
`../../AGENTS.md`.

| Module | What |
|---|---|
| `workshop` | shared core: `ai_dir()` (`<data>/sprites/ai`), `workshop.json` (`load_state()`, `edit_state()`), style prompts, page images. |
| `rig` | rig space: `PX`, `S`, `N`, joints, pivots, waist, compose, head/figure boxes, face ellipse (also used by items and the puppet export). |
| `races` | Races tab: `races.json`, the unisex mannequin, the male / female figures and their backs, the figure **looks** (`looks`: other art styles for a front, one from a Limner portrait as the reference image; `gen_lineup` queues the cast per look), the lineup, ramp preview; job `race`. `clean_figure` (op `character.clean_figure`, job `race_clean`): a bald twin of a figure front as a **new** candidate (a FLUX edit, wording `FIGURE_CLEAN`; the original and the approval stay), checked with `figure_check`, next seed when hair is left (`CLEAN_TRIES`); meta `clean` {of, check, tries}; the lineup lists a cell's twins (`twins`: twin → original) and the Lineup shows "Clean" on a front with the hair badge. |
| `figure_check` | the figure check before the cut: extras on a figure (hair, other): non-skin masses thicker than the outline that reach the background, hair when they start at the head / neck. `extras(rgb, fg)`, `body_mask` (the figure without its hair), `check(path)`, `cached` (`work/cache/figure_check.json`; bump `CHECK_V` when `TUNE` changes); `figure_tint` lives here. `races.lineup()` carries the result per candidate (`checks`, and `pair` when the approved front has hair and the back doesn't): the Lineup's "hair" badge. Imports nothing from this package. Known limits: a big eye at the face's edge can read as hair; hair close behind the body can be missed. |
| `puppet` | the old detection puppet (kept for reference, `tests/test_puppet.py`) and the marionette walk; job `puppet`. |
| `puppet_template` | the rig template (`specs/puppet_template.json`); jobs `tpl`, `tpl_measure`. |
| `puppet_paint` | Paint, Parts, AI fix, skin bands; jobs `paint_fix`, `paint_preview`. Face removal (`blank_head`, mask from `feature_mask`, tuned in `FEATURES`): only the feature marks come off (eyes, brows, nose, mouth; ears, scalp lines, shading stay), then the face-side outline is redrawn where the removal came near it, at the measured line width in the head's line colour. Returns `(rgb, changed, trim)`; the trim is what leaves the head's shape: tusks past the jaw (`tusk_trim`), lashes past the outline, 1–2 px spurs. |
| `puppet_face` | hair and faces; the `paint` job (paint, then face harvest), `face_gen`. |
| `mannequin_fit` | the template fitted onto the approved mannequin, bone by bone (the older `paint_from_mannequin` route). |
| `cut_bench` | `hdart cut-bench [build ...] [--out] [--views] [--figure]`: the cut's CPU half (fit, landmarks, owners, parts put back together) on approved figures, as a sheet per build + `scores.json`; reads the data, writes only its output folder. Run it before and after any change to the fit or the labels (about 40 s per view). |
| `puppet_cut` | an approved figure cut into a paint candidate where it stands: the rig fitted to the figure (its own `template.json`; the fit starts from the figure's proportions, `landmarks`: neck, crotch, ankles, and the torso's anchors (armpits, shoulder tops, hip points, waist, spine), read the same way off the template's own silhouette; the torso is turned and placed by the spine and held to the anchors (`W_ANCHOR`, `W_SPINE`), so chibi and tall figures both work and hair beside the body doesn't pull it off; hair found by `figure_check` is left out of the silhouette the fit reads (`body`, noted in the candidate's meta `figure_check`) but stays in the art), hidden ends painted; the front head's features come off (`puppet_paint.blank_head`), its trim leaves the head part, and the removed pixels (tusks too) are saved as `face_front.png`; job `cut`. |

Import order (no cycles): `figure_check` → `workshop` / `rig` / `races` → `puppet` → `puppet_template` → `puppet_paint` →
`puppet_face` / `puppet_cut`.

Two routes to a paint candidate (`sprites/ai/paint/<build>/<id>/`, same layout): **cut** (`puppet_cut.cut`, male and
female: the approved figure is the art, its `template.json` holds the joints fitted to it, `from.fitted` set) and
**paint** (`puppet_paint.paint`: FLUX paints the shared Template). Everything after (editor, bands, faces, items,
export) reads the candidate's own `template.json` through `puppet_paint.template_for`, never the base Template's joints. Rest-pose canvas: 576 rig px / 1152 paint px, figure at `puppet.PAD`.
