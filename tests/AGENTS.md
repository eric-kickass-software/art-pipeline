# AGENTS.md: `tests/`

Script-style tests: each `test_*.py` is a plain script that asserts and prints `ok` (no pytest). Repo-wide rules:
`../AGENTS.md`.

## Run
- All: `uv run python tests/run_all.py [name-filter]` (each file in its own process, ~10 min; the puppet paint, face,
  cut, items and mannequin-fit tests take most of it). One: `uv run python tests/test_ops.py`.
- From a worktree, `test_harmonize` and `test_puppet` need the real data: `HD_DATA=P:\Tools\art-pipeline`
  (`test_puppet` skips without an approved `human.male` pair).

## Rules
- **No GPU.** `run_all.py` points `HD_COMFY_URL` at a closed port. A test that generates starts the fake ComfyUI
  (`hdart.core.fake_comfy.FakeComfy(respond).start()`, with a `respond` hook to paint keys or record prompts).
- **Frozen specs, never the live `specs/`.** Every test starts with `import fixture_specs` before any `hdart` import:
  it copies `tests/fixtures/specs/` to a temp folder and sets `HD_SPECS`, so Eric's Studio edits can't break a test
  and a test can't write into his specs. Don't assert on live prompt wording or catalogue contents; assert on the
  fixture or on what the code composes from the spec it read. Refresh a fixture file from `specs/` only on purpose.
  The exception is `test_harmonize`, which reads the real crypt set and its approved art (read-only).
- **Temp data.** Point data paths at a temp folder through the env before working: `HD_DATA` (sprites/, work/,
  archive/), `HD_PROJECT`, `HD_LIBRARY`. Paths are functions read per call (`ws.ai_dir()`, `dsets.dun_dir()`,
  `iw.spec_path()`, ...), so setting the env any time before the call is enough; specs are already a per-process
  copy (write into `*.spec_path()` freely). Never junction or copy Eric's data into the repo.
- Exports go into a temp game project (`HD_PROJECT`), never the real Hearthdelve checkout.
- New ops and new rules get a test here. `test_ops.py` covers the registry and the Item Workshop's ops;
  `test_tool_ops.py` the Dungeon, Limner, Character and jobs ops: every op and parameter documented, every op the page
  modules (`studio/js/`) call exists with the arguments they send, the older routes mapped to ops, every page and
  module served, direct calls on temp data, and a throwaway Studio over HTTP (on a free port, temp
  `HD_DATA` / `HD_SPECS`, no GPU). `test_mcp.py` runs `hdart op` and the MCP server (`hdart mcp` over stdio, as
  Claude Code starts it) against a throwaway Studio with hand-made candidates; a failed generate stands in for jobs.
- `test_cut_bench.py` benches one view of a fixture silhouette (`tests/fixtures/figures/`: the fronts of two approved
  figures the cut got wrong, black on white; about 40 s). Use those fixtures for fit and label tests too.
- `test_modules.py` reads `hdart/` (AST): no private cross-module access, no import cycles, an AGENTS.md per package.
- `test_supervisor.py` runs `hdart studio` (the supervisor) on a free port with a fake job module from a temp folder
  (`HD_STUDIO_MODULES`, `--watch`): a change restarts the server, a restart waits for the running job, a syntax error
  is refused until fixed, `studio.restart` works, a dead server is started again (~30 s).
