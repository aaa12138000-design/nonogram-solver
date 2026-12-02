// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
// Reads every puzzle under <input>/<id>/puzzle.txt and writes
// <output>/<id>/solution.txt ('#' filled, '.' empty, one line a row).
//
// Method (written from scratch for this entry):
//  * exact line solving: for each row/column, a forward/backward DP over the
//    clue's blocks finds every cell that is the same in all placements
//    consistent with the cells already known, and marks those cells forced.
//  * propagation to a fixed point over all rows and columns, driven by a
//    queue so only lines touching a changed cell are re-solved.
//  * when propagation stalls, deterministic depth-first search with an undo
//    trail: branch on the line with the fewest consistent placements (counted
//    by a capped DP), trying each placement in order; fall back to branching
//    on one cell of that line when the placement count is large.
//  * the search is bounded by a fixed node budget, never by the wall clock,
//    so two executions write byte-identical output.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Search effort, counted in recursive search nodes (deterministic, not
// time). The budget is set per puzzle in solvePuzzle, sized so the work
// stays bounded: a node's cost grows with the puzzle's side count, so the
// node budget shrinks with it, keeping the worst-case wall time of the
// whole set near a third of the 60 s limit.
const NODE_BUDGET_NUMERATOR = 450000;
const NODE_BUDGET_MIN = 2000;
const NODE_BUDGET_MAX = 20000;
const MAX_PLACEMENTS_TO_BRANCH = 256;
const COUNT_CAP = 100000;

// ---------------------------------------------------------------------------
// Line solving
// ---------------------------------------------------------------------------

// Scratch buffers, reused across calls. Sized for the largest line the
// competition draws (70 cells) and the most blocks a clue can hold (35).
const MAX_N = 80;
const MAX_M = 40;
const W = MAX_M + 1;
const F = new Uint8Array((MAX_N + 2) * W);
const B = new Uint8Array((MAX_N + 2) * W);
const C = new Float64Array((MAX_N + 2) * W);
const lineCells = new Int8Array(MAX_N);
const forced = new Int8Array(MAX_N);
const prefEmpty = new Int16Array(MAX_N + 1);
const diff = new Int16Array(MAX_N + 1);

// Analyse one line of length n with clue blocks[0..m-1] against the cells
// currently known in `cells` (UNKNOWN/FILLED/EMPTY).
// Returns { ok, count } and fills `forced` (length n) with the cells that are
// the same in every placement consistent with the known cells.
// `count` is the number of consistent placements, capped at COUNT_CAP, and
// is only computed when `wantCount` is true.
function analyseLine(cells, n, blocks, wantCount) {
  const m = blocks.length;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  const clear = (s, e) => prefEmpty[e + 1] - prefEmpty[s] === 0;
  // Forward DP: F[i][j] -- the first j blocks placed inside cells [0..i),
  // the mandatory empty cell after a non-final block consumed with it, so a
  // non-final block ends at or before i-2 and the final block at or before
  // i-1.
  for (let i = 0; i <= n + 1; i++) F.fill(0, i * W, i * W + m + 1);
  F[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      if (!F[i * W + j]) continue;
      // Leave cell i empty.
      if (i < n && cells[i] !== FILLED) F[(i + 1) * W + j] = 1;
      // Place block j starting at i.
      if (j < m) {
        const b = blocks[j];
        const e = i + b - 1;
        if (e < n && clear(i, e)) {
          if (j === m - 1) {
            F[(e + 1) * W + j + 1] = 1;
          } else if (e + 1 < n && cells[e + 1] !== FILLED) {
            F[(e + 2) * W + j + 1] = 1;
          }
        }
      }
    }
  }
  if (!F[n * W + m]) return { ok: false, count: 0 };
  // Backward DP: B[i][j] -- blocks j..m-1 placeable inside cells [i..n).
  for (let i = 0; i <= n; i++) B.fill(0, i * W, i * W + m + 1);
  B[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    B[i * W + m] = (cells[i] !== FILLED && B[(i + 1) * W + m]) ? 1 : 0;
    for (let j = 0; j < m; j++) {
      let v = 0;
      if (cells[i] !== FILLED && B[(i + 1) * W + j]) v = 1;
      if (!v) {
        const b = blocks[j];
        const e = i + b - 1;
        if (e < n && clear(i, e)) {
          if (j === m - 1) v = B[(e + 1) * W + m] ? 1 : 0;
          else if (e + 1 < n && cells[e + 1] !== FILLED) v = B[(e + 2) * W + j + 1] ? 1 : 0;
        }
      }
      B[i * W + j] = v;
    }
  }
  // Forced cells.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  // A cell can be filled when some block covers it in a consistent
  // placement; mark every such cell with a difference array.
  for (let j = 0; j < m; j++) {
    const b = blocks[j];
    for (let s = 0; s + b - 1 < n; s++) {
      if (!F[s * W + j]) continue;
      const e = s + b - 1;
      if (!clear(s, e)) continue;
      if (j === m - 1) {
        if (!B[(e + 1) * W + m]) continue;
      } else {
        if (e + 1 >= n || cells[e + 1] === FILLED || !B[(e + 2) * W + j + 1]) continue;
      }
      diff[s]++;
      diff[e + 1]--;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diff[i];
    const canFill = run > 0;
    let canEmpty = false;
    if (cells[i] === UNKNOWN) {
      // Split the blocks around cell i: for a non-final split the first j
      // blocks sit inside [0..i+1) (their last block ends at or before i-1,
      // so cell i is its gap or an empty cell) and the rest start at or
      // after i+1; for the final split all blocks must already sit inside
      // [0..i), since F[i+1][m] would also admit the last block covering
      // cell i itself.
      for (let j = 0; j < m; j++) {
        if (F[(i + 1) * W + j] && B[(i + 1) * W + j]) { canEmpty = true; break; }
      }
      if (!canEmpty && F[i * W + m] && B[(i + 1) * W + m]) canEmpty = true;
    } else {
      canEmpty = cells[i] === EMPTY;
    }
    if (cells[i] === UNKNOWN) {
      if (canFill && !canEmpty) forced[i] = FILLED;
      else if (canEmpty && !canFill) forced[i] = EMPTY;
      else forced[i] = UNKNOWN;
    } else {
      forced[i] = cells[i];
    }
  }
  if (!wantCount) return { ok: true, count: -1 };
  // Placement count (capped), same transitions as the forward DP.
  for (let i = 0; i <= n + 1; i++) C.fill(0, i * W, i * W + m + 1);
  C[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      const cur = C[i * W + j];
      if (!cur) continue;
      if (i < n && cells[i] !== FILLED) {
        C[(i + 1) * W + j] = Math.min(COUNT_CAP, C[(i + 1) * W + j] + cur);
      }
      if (j < m) {
        const b = blocks[j];
        const e = i + b - 1;
        if (e < n && clear(i, e)) {
          if (j === m - 1) {
            C[(e + 1) * W + j + 1] = Math.min(COUNT_CAP, C[(e + 1) * W + j + 1] + cur);
          } else if (e + 1 < n && cells[e + 1] !== FILLED) {
            C[(e + 2) * W + j + 1] = Math.min(COUNT_CAP, C[(e + 2) * W + j + 1] + cur);
          }
        }
      }
    }
  }
  return { ok: true, count: C[n * W + m] };
}

// Count the placements of one line consistent with the known cells, capped
// at COUNT_CAP. Only the forward counting DP: cheaper than analyseLine,
// used to pick the branching line.
function countPlacements(cells, n, blocks) {
  const m = blocks.length;
  prefEmpty[0] = 0;
  for (let i = 0; i < n; i++) prefEmpty[i + 1] = prefEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  for (let i = 0; i <= n + 1; i++) C.fill(0, i * W, i * W + m + 1);
  C[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let j = 0; j <= m; j++) {
      const cur = C[i * W + j];
      if (!cur) continue;
      if (i < n && cells[i] !== FILLED) {
        C[(i + 1) * W + j] = Math.min(COUNT_CAP, C[(i + 1) * W + j] + cur);
      }
      if (j < m) {
        const b = blocks[j];
        const e = i + b - 1;
        if (e < n && prefEmpty[e + 1] - prefEmpty[i] === 0) {
          if (j === m - 1) {
            C[(e + 1) * W + j + 1] = Math.min(COUNT_CAP, C[(e + 1) * W + j + 1] + cur);
          } else if (e + 1 < n && cells[e + 1] !== FILLED) {
            C[(e + 2) * W + j + 1] = Math.min(COUNT_CAP, C[(e + 2) * W + j + 1] + cur);
          }
        }
      }
    }
  }
  return C[n * W + m];
}

// Enumerate every placement of one line consistent with the known cells,
// writing each as a full line (FILLED/EMPTY per cell) into `out`.
// Stops after `limit` placements; returns the number written.
function enumeratePlacements(cells, n, blocks, out, limit) {
  const m = blocks.length;
  const line = new Int8Array(n).fill(EMPTY);
  let written = 0;
  function rec(j, pos) {
    if (written >= limit) return;
    if (j === m) {
      for (let k = pos; k < n; k++) if (cells[k] === FILLED) return;
      out.push(Int8Array.from(line));
      written++;
      return;
    }
    const b = blocks[j];
    let rest = 0;
    for (let t = j + 1; t < m; t++) rest += blocks[t] + 1;
    const lastStart = n - b - rest;
    for (let s = pos; s <= lastStart; s++) {
      let ok = true;
      for (let k = pos; k < s; k++) if (cells[k] === FILLED) { ok = false; break; }
      if (!ok) break; // any later start keeps this filled cell empty too
      for (let k = s; k < s + b; k++) if (cells[k] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      if (j < m - 1 && cells[s + b] === FILLED) continue;
      for (let k = s; k < s + b; k++) line[k] = FILLED;
      const nextPos = j === m - 1 ? s + b : s + b + 1;
      if (j < m - 1) line[s + b] = EMPTY;
      rec(j + 1, nextPos);
      for (let k = s; k < s + b; k++) line[k] = EMPTY;
      if (written >= limit) return;
    }
  }
  rec(0, 0);
  return written;
}

// ---------------------------------------------------------------------------
// Puzzle
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let r = 0; r < height; r++) rows.push(clue(lines[1 + r] ?? '0'));
  for (let c = 0; c < width; c++) cols.push(clue(lines[1 + height + c] ?? '0'));
  return { width, height, rows, cols };
}

function solvePuzzle(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const grid = new Int8Array(W * H); // 0 unknown
  const trail = []; // positions assigned, in order (undo trail)
  const queue = [];
  const inQueue = new Uint8Array(H + W);
  const nodeBudget = Math.max(
    NODE_BUDGET_MIN,
    Math.min(NODE_BUDGET_MAX, Math.floor(NODE_BUDGET_NUMERATOR / (W + H))),
  );
  let nodes = 0;
  let budgetOut = false;

  const markRow = (r) => { if (!inQueue[r]) { inQueue[r] = 1; queue.push(r); } };
  const markCol = (c) => { if (!inQueue[H + c]) { inQueue[H + c] = 1; queue.push(H + c); } };
  const clearQueue = () => { queue.length = 0; inQueue.fill(0); };

  // Propagate forced cells to a fixed point, draining the queue of dirty
  // lines. Returns 'solved', 'stuck' or 'contradiction'. Assignments are
  // recorded on the trail so the caller can undo them.
  function propagate() {
    let head = 0;
    while (head < queue.length) {
      const idx = queue[head++];
      inQueue[idx] = 0;
      const isRow = idx < H;
      const li = isRow ? idx : idx - H;
      const n = isRow ? W : H;
      const blocks = isRow ? rows[li] : cols[li];
      for (let k = 0; k < n; k++) {
        lineCells[k] = isRow ? grid[li * W + k] : grid[k * W + li];
      }
      const { ok } = analyseLine(lineCells, n, blocks, false);
      if (!ok) { clearQueue(); return 'contradiction'; }
      for (let k = 0; k < n; k++) {
        const f = forced[k];
        if (f === UNKNOWN) continue;
        const pos = isRow ? li * W + k : k * W + li;
        if (grid[pos] === UNKNOWN) {
          grid[pos] = f;
          trail.push(pos);
          if (isRow) markCol(k); else markRow(k);
        } else if (grid[pos] !== f) {
          clearQueue();
          return 'contradiction';
        }
      }
    }
    queue.length = 0;
    return trail.length === W * H ? 'solved' : 'stuck';
  }

  // Try one value for one cell, propagate, and undo unless it solves the
  // puzzle. Returns 'solved', 'stuck' or 'contradiction'.
  function tryValue(pos, v) {
    const mark = trail.length;
    const r = (pos / W) | 0;
    const c = pos % W;
    grid[pos] = v;
    trail.push(pos);
    markRow(r);
    markCol(c);
    const st = propagate();
    if (st === 'solved') return 'solved';
    while (trail.length > mark) grid[trail.pop()] = UNKNOWN;
    clearQueue();
    return st;
  }

  // Force one value for one cell and propagate, keeping the result.
  function forceValue(pos, v) {
    const r = (pos / W) | 0;
    const c = pos % W;
    grid[pos] = v;
    trail.push(pos);
    markRow(r);
    markCol(c);
    return propagate();
  }

  // Probing: for every unknown cell, try both values. When one value leads
  // to a contradiction, the other is forced. One pass over the cells in
  // row-major order; returns 'solved', 'contradiction', 'progress' (at
  // least one cell was forced) or 'none'.
  function probePass() {
    let forcedAny = false;
    for (let pos = 0; pos < W * H; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      let st = tryValue(pos, FILLED);
      if (st === 'solved') return 'solved';
      if (st === 'contradiction') {
        st = forceValue(pos, EMPTY);
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        forcedAny = true;
        continue;
      }
      st = tryValue(pos, EMPTY);
      if (st === 'solved') return 'solved';
      if (st === 'contradiction') {
        st = forceValue(pos, FILLED);
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        forcedAny = true;
      }
    }
    return forcedAny ? 'progress' : 'none';
  }

  function search() {
    if (budgetOut) return false;
    nodes++;
    if (nodes > nodeBudget) { budgetOut = true; return false; }
    const status = propagate();
    if (status === 'solved') return true;
    if (status === 'contradiction') return false;
    // Pick the branching line: rows first, the row with the fewest
    // consistent placements (counted by a capped DP), stopping early at a
    // row with two placements; columns only when no row can branch.
    // (Branching on a column first was measured to explode the search on
    // these puzzles, while rows-first keeps it small.)
    let best = null;
    for (let r = 0; r < H; r++) {
      let hasUnknown = false;
      for (let k = 0; k < W; k++) if (grid[r * W + k] === UNKNOWN) { hasUnknown = true; break; }
      if (!hasUnknown) continue;
      for (let k = 0; k < W; k++) lineCells[k] = grid[r * W + k];
      const count = countPlacements(lineCells, W, rows[r]);
      if (count <= 1) continue;
      if (!best || count < best.count) best = { isRow: true, idx: r, count };
      if (count === 2) break;
    }
    if (!best) {
      for (let c = 0; c < W; c++) {
        let hasUnknown = false;
        for (let k = 0; k < H; k++) if (grid[k * W + c] === UNKNOWN) { hasUnknown = true; break; }
        if (!hasUnknown) continue;
        for (let k = 0; k < H; k++) lineCells[k] = grid[k * W + c];
        const count = countPlacements(lineCells, H, cols[c]);
        if (count <= 1) continue;
        if (!best || count < best.count) best = { isRow: false, idx: c, count };
        if (count === 2) break;
      }
    }
    if (!best) return false; // stuck with no branchable line
    const n = best.isRow ? W : H;
    const blocks = best.isRow ? rows[best.idx] : cols[best.idx];
    for (let k = 0; k < n; k++) {
      lineCells[k] = best.isRow ? grid[best.idx * W + k] : grid[k * W + best.idx];
    }
    // Apply a branch (a list of [pos, value] assignments), mark the lines
    // touching each assigned cell dirty, recurse, then undo the branch --
    // but only when it failed: on success the trail holds the solution
    // and must stay.
    const withBranch = (assigns) => {
      const mark = trail.length;
      for (const [pos, v] of assigns) {
        grid[pos] = v;
        trail.push(pos);
        markRow((pos / W) | 0);
        markCol(pos % W);
      }
      const ok = search();
      if (!ok) {
        while (trail.length > mark) grid[trail.pop()] = UNKNOWN;
        clearQueue();
      }
      return ok;
    };
    if (best.count <= MAX_PLACEMENTS_TO_BRANCH) {
      const placements = [];
      enumeratePlacements(lineCells, n, blocks, placements, MAX_PLACEMENTS_TO_BRANCH + 1);
      for (const p of placements) {
        const assigns = [];
        for (let k = 0; k < n; k++) {
          const pos = best.isRow ? best.idx * W + k : k * W + best.idx;
          if (grid[pos] === UNKNOWN) assigns.push([pos, p[k]]);
        }
        if (withBranch(assigns)) return true;
        if (budgetOut) return false;
      }
      return false;
    }
    // Too many placements: branch on a single unknown cell of the line.
    let cell = -1;
    for (let k = 0; k < n; k++) if (lineCells[k] === UNKNOWN) { cell = k; break; }
    const pos = best.isRow ? best.idx * W + cell : cell * W + best.idx;
    for (const v of [FILLED, EMPTY]) {
      if (withBranch([[pos, v]])) return true;
      if (budgetOut) return false;
    }
    return false;
  }

  for (let r = 0; r < H; r++) markRow(r);
  for (let c = 0; c < W; c++) markCol(c);
  let solved = propagate() === 'solved';
  // Probe until a pass forces nothing more (bounded passes, deterministic).
  let probeContradiction = false;
  if (!solved) {
    for (let pass = 0; pass < 5; pass++) {
      const res = probePass();
      if (res === 'solved') { solved = true; break; }
      if (res === 'contradiction') { probeContradiction = true; break; }
      if (res === 'none') break;
    }
    if (!solved && trail.length === W * H) solved = true;
  }
  if (!solved && !probeContradiction) solved = search();
  const lines = [];
  for (let r = 0; r < H; r++) {
    let s = '';
    for (let c = 0; c < W; c++) s += grid[r * W + c] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return { text: lines.join('\n') + '\n', solved, nodes, budgetOut };
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const dir = join(I, id);
  let st;
  try { st = statSync(dir); } catch { continue; }
  if (!st.isDirectory()) continue;
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(dir, 'puzzle.txt'), 'utf8'));
  } catch { continue; }
  const res = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), res.text);
}
