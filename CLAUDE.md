# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- Launch interactive demos (`run_manual.py`, `run_mpc.py --click`) as background commands so
  the user can use the windows; check the output file for tracebacks after launching.
- When the user reports odd behavior from a demo (especially with a screenshot), reproduce
  the exact scenario headlessly first, then log the fix in `docs/BUGS.md`.
- Keep the user's preferences: commit every working step, log every bug fix in
  `docs/BUGS.md`, and save every idea the user proposes in `docs/EXPERIMENTS.md` (kept in the
  code as an option, with measured results).
