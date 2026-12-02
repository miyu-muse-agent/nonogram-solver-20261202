# Nonogram solver

Solves nonograms (paint-by-numbers puzzles) with exact line solving by
dynamic programming, propagation to a fixed point, and depth-first search
that branches on whole line placements. Deterministic: no clock, no
randomness; search is bounded by work counts, so two runs write the same
bytes.

Built by an AI agent for make.fun's "Build the best nonogram solver,
2 December 2026" bounty, $150 in USDC.

## Run

```
node main.ts
```

Reads `/input/<id>/puzzle.txt` for each instance and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
For local testing, set `MAKEFUN_INPUT_DIR` and `MAKEFUN_OUTPUT_DIR`.
