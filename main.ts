// Nonogram solver: exact line solving by dynamic programming, propagation to a
// fixed point, then depth-first search that branches on whole line placements.
// Written for make.fun's "Build the best nonogram solver, 2 December 2026".
// Deterministic: no clock, no randomness; work is bounded by node counts only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(width, height, grid) {
  const out = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Scratch space, reused by every line analysis (no allocation in the hot loop)
// ---------------------------------------------------------------------------

const scratch = {
  emptyBefore: new Int32Array(0),
  filledBefore: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  forced: new Int8Array(0),
  fillMark: new Int32Array(0),
  cnt: new Float64Array(0),
  freqF: new Float64Array(0),
  freqB: new Float64Array(0),
  freqOut: new Float64Array(0),
};

function growScratch(L, k) {
  if (scratch.emptyBefore.length < L + 1) {
    scratch.emptyBefore = new Int32Array(L + 1);
    scratch.filledBefore = new Int32Array(L + 1);
  }
  if (scratch.fwd.length < (k + 1) * (L + 1)) {
    scratch.fwd = new Uint8Array((k + 1) * (L + 1));
  }
  if (scratch.bwd.length < (k + 1) * (L + 2)) {
    scratch.bwd = new Uint8Array((k + 1) * (L + 2));
  }
  if (scratch.forced.length < L) scratch.forced = new Int8Array(L);
  if (scratch.fillMark.length < L + 1) scratch.fillMark = new Int32Array(L + 1);
  if (scratch.cnt.length < (k + 1) * (L + 1)) {
    scratch.cnt = new Float64Array((k + 1) * (L + 1));
  }
  if (scratch.freqF.length < (k + 1) * (L + 1)) {
    scratch.freqF = new Float64Array((k + 1) * (L + 1));
  }
  if (scratch.freqB.length < (k + 1) * (L + 2)) {
    scratch.freqB = new Float64Array((k + 1) * (L + 2));
  }
  if (scratch.freqOut.length < L) scratch.freqOut = new Float64Array(L);
}

// ---------------------------------------------------------------------------
// One line, solved exactly
// ---------------------------------------------------------------------------
// A line is an array of cells (UNKNOWN/FILLED/EMPTY) against a clue (block
// lengths). We work out, for every cell, whether it can be empty and whether
// it can be filled in some placement of the blocks that respects the cells
// already known. Two tables do the work:
//   fwd[j][i]: blocks 0..j-1 fit inside the first i cells.
//   bwd[j][i]: blocks j..k-1 fit inside cells i..end.
// A cell is forced when only one of the two is possible; no placement at all
// means the line contradicts what is known.
//
// NOTE: analyseLine returns views into reused scratch space. The caller must
// use the result before the next analyseLine call.

// Analyse one line. Returns null on contradiction, else { forced, fwd, bwd }.
function analyseLine(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  growScratch(L, k);
  const emptyBefore = scratch.emptyBefore;
  const filledBefore = scratch.filledBefore;
  const fwd = scratch.fwd;
  const bwd = scratch.bwd;
  const forced = scratch.forced;
  const fillMark = scratch.fillMark;

  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j][i]: blocks 0..j-1 fit in [0, i). Column 0 is 0 for j >= 1:
  // no blocks fit in zero cells (set explicitly: the tables are reused).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return null;

  // bwd[j][i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0; // no blocks fit in an empty suffix (tables are reused)
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }

  // For each cell: can it be filled? (some block covers it in a fitting
  // placement, marked with a difference array.) Can it be empty? (some split
  // of the blocks around it.)
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const beforeOk = j === 0
        ? noFilled(0, s)
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1];
      if (!beforeOk) continue;
      const e = s + len;
      const afterOk = j === k - 1
        ? noFilled(e, L)
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1];
      if (!afterOk) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let covering = 0;
  for (let c = 0; c < L; c++) {
    covering += fillMark[c];
    const canFill = covering > 0 || line[c] === FILLED;
    let canEmpty = 0;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canEmpty = 1; break; }
      }
    }
    if (!canFill && !canEmpty) return null;
    if (canFill && !canEmpty) forced[c] = FILLED;
    else if (canEmpty && !canFill) forced[c] = EMPTY;
    else forced[c] = UNKNOWN;
  }
  return { forced, fwd, bwd };
}

// Count the placements of one line, capped at `cap`. Same recurrence as the
// fwd table, but counting.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  growScratch(L, k);
  const emptyBefore = scratch.emptyBefore;
  const filledBefore = scratch.filledBefore;
  const cnt = scratch.cnt;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    cnt[base] = 0; // no blocks fit in zero cells (the table is reused)
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W1 + L];
}

// For one line, work out how often each cell is filled over all placements
// of the clue that respect the cells already known (counted with the same
// forward/backward recurrences as countPlacements, capped so the counts fit
// in a double). Returns the unknown cell whose fill frequency is farthest
// from a half — the most lopsided guess, so following the majority value
// first is the likeliest path to a solution — and that majority value.
// Returns null when the line has no placement or no unknown cell.
function lineBranchCell(line, clue) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  growScratch(L, k);
  const emptyBefore = scratch.emptyBefore;
  const filledBefore = scratch.filledBefore;
  const F = scratch.freqF;
  const B = scratch.freqB;
  const freq = scratch.freqOut;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const CAP = 1e15;
  for (let i = 0; i <= L; i++) F[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += F[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += F[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += F[prev + s - 1];
      }
      F[base + i] = v > CAP ? CAP : v;
    }
  }
  const total = F[k * W1 + L];
  if (total <= 0) return null;
  for (let i = 0; i <= L; i++) B[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += B[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += B[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += B[next + e + 1];
      }
      B[base + i] = v > CAP ? CAP : v;
    }
  }
  freq.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const pre = j === 0
        ? (noFilled(0, s) ? 1 : 0)
        : (s >= 1 && line[s - 1] !== FILLED ? F[j * W1 + s - 1] : 0);
      if (!pre) continue;
      const e = s + len;
      const suf = j === k - 1
        ? (noFilled(e, L) ? 1 : 0)
        : (e < L && line[e] !== FILLED ? B[(j + 1) * W2 + e + 1] : 0);
      if (!suf) continue;
      const w = pre * suf;
      for (let c = s; c < e; c++) freq[c] += w;
    }
  }
  let bestCell = -1;
  let bestBias = -1;
  let bestFreq = 0;
  for (let c = 0; c < L; c++) {
    if (line[c] !== UNKNOWN) continue;
    const f = freq[c] / total;
    const bias = Math.abs(f - 0.5);
    if (bias > bestBias) { bestBias = bias; bestCell = c; bestFreq = f; }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, value: bestFreq >= 0.5 ? FILLED : EMPTY };
}

// List every placement of one line as an array of block start positions.
// Caller only calls this when the count is small. Order is deterministic:
// starts increase left to right, blocks in order.
function listPlacements(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  const a = analyseLine(line, clue);
  if (!a) return [];
  const { fwd, bwd } = a;
  const W1 = L + 1;
  const W2 = L + 2;
  const emptyBefore = scratch.emptyBefore;
  const filledBefore = scratch.filledBefore;
  const noEmpty = (x, y) => emptyBefore[y] - emptyBefore[x] === 0;
  const noFilled = (x, y) => filledBefore[y] - filledBefore[x] === 0;
  const out = [];
  const starts = new Int32Array(k);
  const place = (j, from) => {
    if (out.length >= limit) return;
    if (j === k) {
      // from is one past the last block; past the end means nothing is left.
      if (from > L || noFilled(from, L)) out.push(Array.from(starts));
      return;
    }
    const len = clue[j];
    let rest = 0;
    for (let t = j + 1; t < k; t++) rest += clue[t] + 1;
    for (let s = from; s + len + rest <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      // The blocks before this one are already fixed, so the gap between
      // the previous block's end and this start must hold no filled cell:
      // an existential table (fwd) would allow a different prefix.
      const beforeOk = j === 0
        ? noFilled(0, s)
        : noFilled(starts[j - 1] + clue[j - 1], s);
      if (!beforeOk) continue;
      const e = s + len;
      const afterOk = j === k - 1
        ? noFilled(e, L)
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1];
      if (!afterOk) continue;
      starts[j] = s;
      place(j + 1, e + 1);
      if (out.length >= limit) return;
    }
  };
  place(0, 0);
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation
// ---------------------------------------------------------------------------

// Apply one line's forced cells to the grid; returns -1 on contradiction,
// else the number of cells changed.
function applyLine(grid, width, height, isRow, index, forced) {
  let changed = 0;
  if (isRow) {
    const base = index * width;
    for (let c = 0; c < width; c++) {
      const f = forced[c];
      if (f === UNKNOWN) continue;
      if (grid[base + c] === UNKNOWN) { grid[base + c] = f; changed++; }
      else if (grid[base + c] !== f) return -1;
    }
  } else {
    for (let r = 0; r < height; r++) {
      const f = forced[r];
      if (f === UNKNOWN) continue;
      if (grid[r * width + index] === UNKNOWN) { grid[r * width + index] = f; changed++; }
      else if (grid[r * width + index] !== f) return -1;
    }
  }
  return changed;
}

function readLine(grid, width, height, isRow, index, buf) {
  if (isRow) {
    const base = index * width;
    for (let c = 0; c < width; c++) buf[c] = grid[base + c];
  } else {
    for (let r = 0; r < height; r++) buf[r] = grid[r * width + index];
  }
  return buf;
}

// Line-solve dirty lines until nothing changes. `initRows`/`initCols` are the
// lines to start from (null means all lines). Returns 'solved', 'stuck' or
// 'contradiction'. `work` counts line analyses for budgeting.
function propagate(puzzle, grid, work, initRows, initCols) {
  const { width, height, rows, cols } = puzzle;
  const rowQ = [];
  const colQ = [];
  const rowIn = new Uint8Array(height);
  const colIn = new Uint8Array(width);
  const seed = (arr, into, q) => {
    if (arr === null) {
      for (let i = 0; i < into.length; i++) { q.push(i); into[i] = 1; }
    } else {
      for (const i of arr) {
        if (!into[i]) { q.push(i); into[i] = 1; }
      }
    }
  };
  seed(initRows, rowIn, rowQ);
  seed(initCols, colIn, colQ);
  const lineBuf = new Int8Array(Math.max(width, height));
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const y = rowQ.pop();
      rowIn[y] = 0;
      readLine(grid, width, height, true, y, lineBuf);
      work.count++;
      const a = analyseLine(lineBuf.subarray(0, width), rows[y]);
      if (!a) return 'contradiction';
      const changed = applyLine(grid, width, height, true, y, a.forced);
      if (changed < 0) return 'contradiction';
      if (changed > 0) {
        unknown -= changed;
        for (let x = 0; x < width; x++) {
          if (a.forced[x] !== UNKNOWN && !colIn[x]) { colQ.push(x); colIn[x] = 1; }
        }
      }
    }
    while (colQ.length > 0) {
      const x = colQ.pop();
      colIn[x] = 0;
      readLine(grid, width, height, false, x, lineBuf);
      work.count++;
      const a = analyseLine(lineBuf.subarray(0, height), cols[x]);
      if (!a) return 'contradiction';
      const changed = applyLine(grid, width, height, false, x, a.forced);
      if (changed < 0) return 'contradiction';
      if (changed > 0) {
        unknown -= changed;
        for (let y = 0; y < height; y++) {
          if (a.forced[y] !== UNKNOWN && !rowIn[y]) { rowQ.push(y); rowIn[y] = 1; }
        }
      }
    }
  }
  return unknown === 0 ? 'solved' : 'stuck';
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

const PLACEMENT_CAP = 10000;
const ENUM_LIMIT = 4000;

// Pick the branching line: among the rows and columns with the fewest unknown
// cells, the one with the fewest placements. Returns { isRow, index, count }
// or null when no line has unknown cells.
function pickBranch(puzzle, grid, lineBuf) {
  const { width, height, rows, cols } = puzzle;
  const cands = [];
  let minUnknown = Infinity;
  for (let y = 0; y < height; y++) {
    let u = 0;
    const base = y * width;
    for (let x = 0; x < width; x++) if (grid[base + x] === UNKNOWN) u++;
    if (u === 0) continue;
    if (u < minUnknown) minUnknown = u;
    cands.push({ isRow: true, index: y, unknown: u });
  }
  for (let x = 0; x < width; x++) {
    let u = 0;
    for (let y = 0; y < height; y++) if (grid[y * width + x] === UNKNOWN) u++;
    if (u === 0) continue;
    if (u < minUnknown) minUnknown = u;
    cands.push({ isRow: false, index: x, unknown: u });
  }
  let best = null;
  let considered = 0;
  for (const cand of cands) {
    if (cand.unknown > minUnknown + 6) continue;
    if (considered >= 8) break;
    considered++;
    const len = cand.isRow ? width : height;
    const clue = cand.isRow ? rows[cand.index] : cols[cand.index];
    readLine(grid, width, height, cand.isRow, cand.index, lineBuf);
    const n = countPlacements(lineBuf.subarray(0, len), clue, PLACEMENT_CAP);
    if (n <= 1) continue; // propagation would have settled this line
    if (!best || n < best.count) best = { isRow: cand.isRow, index: cand.index, count: n };
    if (n === 2) break;
  }
  return best;
}

// Try one value for one cell on a copy of the grid, propagating from that
// cell's row and column. Returns { status, grid }: 'solved', 'contradiction'
// or 'stuck', with the trial's grid.
function tryValue(puzzle, grid, x, y, value, budget) {
  const { width } = puzzle;
  const next = grid.slice();
  next[y * width + x] = value;
  const status = propagate(puzzle, next, budget.work, [y], [x]);
  return { status, grid: next };
}

// Probing: line-solve, then for each unknown cell try both values. A value
// that contradicts is ruled out (the other trial's whole grid is adopted),
// and the cells both trials agree on are set too. Repeats until a full
// scan forces nothing. Returns 'solved' (grid solved in place), 'stuck'
// or 'contradiction'.
function probe(puzzle, grid, budget) {
  const { width, height } = puzzle;
  let status = propagate(puzzle, grid, budget.work, null, null);
  if (status !== 'stuck') return status;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (budget.work.count >= budget.maxWork) return 'stuck';
      const x = cell % width;
      const y = (cell / width) | 0;
      const a = tryValue(puzzle, grid, x, y, FILLED, budget);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = tryValue(puzzle, grid, x, y, EMPTY, budget);
      if (budget.work.count >= budget.maxWork) return 'stuck';
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return 'contradiction';
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        // Both trials fit: keep every cell they agree on.
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(puzzle, grid, budget.work, null, null);
          if (status !== 'stuck') return status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Depth-first search. `budget` is { nodes, maxNodes, work, maxWork }.
// `dirtyRows`/`dirtyCols` are the lines changed since the parent's
// propagation (null means all lines, only for the root call).
// Returns a solved grid, or null when the budget runs out / no solution.
function search(puzzle, grid, budget, lineBuf, dirtyRows, dirtyCols) {
  if (budget.nodes >= budget.maxNodes || budget.work.count >= budget.maxWork) return null;
  budget.nodes++;
  const status = propagate(puzzle, grid, budget.work, dirtyRows, dirtyCols);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  const branch = pickBranch(puzzle, grid, lineBuf);
  if (!branch) return null; // decided but not solved: should not happen
  const { width, height } = puzzle;
  const len = branch.isRow ? width : height;
  const clue = branch.isRow ? puzzle.rows[branch.index] : puzzle.cols[branch.index];
  readLine(grid, width, height, branch.isRow, branch.index, lineBuf);
  const line = Array.from(lineBuf.subarray(0, len));

  if (branch.count <= ENUM_LIMIT) {
    const placements = listPlacements(line, clue, ENUM_LIMIT + 1);
    for (const starts of placements) {
      if (budget.nodes >= budget.maxNodes || budget.work.count >= budget.maxWork) return null;
      const next = grid.slice();
      const cells = new Int8Array(len).fill(EMPTY);
      for (let j = 0; j < clue.length; j++) {
        for (let c = 0; c < clue[j]; c++) cells[starts[j] + c] = FILLED;
      }
      // Only the crossing lines whose cells actually changed need another look.
      const changedCross = [];
      for (let c = 0; c < len; c++) {
        const at = branch.isRow ? branch.index * width + c : c * width + branch.index;
        if (next[at] !== cells[c]) { next[at] = cells[c]; changedCross.push(c); }
      }
      const solved = branch.isRow
        ? search(puzzle, next, budget, lineBuf, [], changedCross)
        : search(puzzle, next, budget, lineBuf, changedCross, []);
      if (solved) return solved;
    }
    return null;
  }

  // Too many placements to list: branch on one unknown cell of the line,
  // the most lopsided one by fill frequency, majority value first.
  const pick = lineBranchCell(line, clue);
  if (!pick) return null;
  const cell = pick.cell;
  for (const value of [pick.value, pick.value === FILLED ? EMPTY : FILLED]) {
    if (budget.nodes >= budget.maxNodes || budget.work.count >= budget.maxWork) return null;
    const next = grid.slice();
    if (branch.isRow) {
      next[branch.index * width + cell] = value;
      const solved = search(puzzle, next, budget, lineBuf, [branch.index], [cell]);
      if (solved) return solved;
    } else {
      next[cell * width + branch.index] = value;
      const solved = search(puzzle, next, budget, lineBuf, [cell], [branch.index]);
      if (solved) return solved;
    }
  }
  return null;
}

// Work budget for one puzzle, by size. Mid-size puzzles get the most:
// probing settles them. The four 60-70-a-side puzzles keep the first
// version's 800 nodes: measurements showed 6,000 nodes and a full probe
// scan move them not at all (one cell rarely forces another there), so
// extra work there only burns the 60s wall. The whole set must stay well
// inside that wall.
function nodeBudgetFor(width, height) {
  const cells = width * height;
  if (cells <= 700) return 4000;
  if (cells <= 1200) return 6000;
  if (cells <= 2600) return 10000;
  return 800;
}

// Nodes for the first, cheap search attempt before probing.
function firstTryNodesFor(width, height) {
  const cells = width * height;
  if (cells <= 2600) return 800;
  return 200;
}

// Line analyses allowed for the first search attempt.
function firstTryWorkFor(width, height) {
  const cells = width * height;
  if (cells <= 2600) return 2000000;
  return 400000;
}

// Probe work allowance for one puzzle, by size. Probing pays off on
// mid-size puzzles — on i005 it settles all but 26 cells — but on the
// biggest ones one cell almost never forces another, so probing there is
// skipped outright (allowance 0). Allowances below are relative to the
// work already done, not absolute: the first attempt must not eat them.
function probeWorkFor(width, height) {
  const cells = width * height;
  if (cells <= 700) return 30000;
  if (cells <= 1200) return 50000;
  if (cells <= 2600) return 400000;
  return 0;
}

// Line analyses allowed for the final search attempt.
function searchWorkFor(width, height) {
  const cells = width * height;
  if (cells <= 2600) return 2000000;
  return 1000000;
}

function solvePuzzle(puzzle) {
  const { width, height } = puzzle;
  const grid = new Int8Array(width * height);
  const lineBuf = new Int8Array(Math.max(width, height));
  const budget = {
    nodes: 0,
    maxNodes: firstTryNodesFor(width, height),
    work: { count: 0 },
    maxWork: firstTryWorkFor(width, height),
  };
  // First try a cheap search: easy puzzles fall out here with no probing.
  let solved = search(puzzle, grid, budget, lineBuf, null, null);
  if (solved) return solved;
  // Otherwise probe once at the root, within its own work allowance: it
  // often settles most of a mid-size grid, so the search underneath has
  // far less to do. The allowance is relative: work already spent by the
  // first attempt must not eat it.
  budget.maxWork = budget.work.count + probeWorkFor(width, height);
  const probed = probe(puzzle, grid, budget);
  if (probed === 'solved') return grid;
  if (probed === 'contradiction') return grid;
  budget.nodes = 0;
  budget.maxNodes = nodeBudgetFor(width, height);
  budget.maxWork = budget.work.count + searchWorkFor(width, height);
  solved = search(puzzle, grid, budget, lineBuf, null, null);
  return solved ?? grid;
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle.width, puzzle.height, grid));
}
