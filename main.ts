// Rubik's Cube solver — an original implementation of Herbert Kociemba's
// two-phase algorithm.
//
// How it works: every cube is described by coordinates (edge flip, corner
// twist, the positions of the middle-slice edges, and the permutations of the
// corners and of the up/down edges). Phase 1 drives the cube into the
// subgroup G1 = <U, D, R2, L2, F2, B2> (edges and corners oriented, slice
// edges in the slice); phase 2 finishes inside G1 using only its ten moves.
// Both phases are iterative-deepening searches guided by pruning tables
// (exact distances on coordinate pairs) built once at startup.
//
// The search keeps going after its first solution and keeps every shorter
// one it finds, until a fixed node budget is spent. The budget is a count of
// search nodes, never the clock, so two runs write byte-identical output.
// Node 22 runs this file as-is (plain JavaScript, no TypeScript syntax).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ------------------------------------------------------------------ combinatorics

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800];
// Pascal's triangle up to C(12, 6).
const CNK = Array.from({ length: 13 }, () => new Array(13).fill(0));
for (let n = 0; n <= 12; n++) {
  CNK[n][0] = CNK[n][n] = 1;
  for (let k = 1; k < n; k++) CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
}
const cnk = (n, k) => (k < 0 || k > n || n < 0 || n > 12 ? 0 : CNK[n][k]);

// ------------------------------------------------------------------ cube model
//
// Faces in Kociemba's order: U, R, F, D, L, B (0..5). Corners URF, UFL, ULB,
// UBR, DFR, DLF, DBL, DRB (0..7). Edges UR, UF, UL, UB, DR, DF, DL, DB, FR,
// FL, BL, BR (0..11). A cube is its corner permutation/orientation and its
// edge permutation/orientation. The six quarter turns below are the standard
// definitions of a face turn (which cubie moves where, and how it twists).

const URF = 0, UFL = 1, ULB = 2, UBR = 3, DFR = 4, DLF = 5, DBL = 6, DRB = 7;
const UR = 0, UF = 1, UL = 2, UB = 3, DR = 4, DF = 5, DL = 6, DB = 7, FR = 8, FL = 9, BL = 10, BR = 11;

// Each entry: the cubie that moves into each slot, and the orientation added.
const BASIC = [
  { cp: [UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR], co: [2, 0, 0, 1, 1, 0, 0, 2],
    ep: [FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB], co: [1, 2, 0, 0, 2, 1, 0, 0],
    ep: [UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB], co: [0, 1, 2, 0, 0, 2, 1, 0],
    ep: [UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL], co: [0, 0, 1, 2, 0, 0, 2, 1],
    ep: [UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

const FACES = 'URFDLB';
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// The facelets of each corner and edge, as indices into the 54-letter string
// (faces U, R, F, D, L, B, nine facelets each, row by row from outside).
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

class Cube {
  constructor() {
    this.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  // One clockwise quarter turn of face f, in place.
  quarter(f) {
    const m = BASIC[f];
    const cp = this.cp, co = this.co, ep = this.ep, eo = this.eo;
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let i = 0; i < 8; i++) { ncp[i] = cp[m.cp[i]]; nco[i] = (co[m.cp[i]] + m.co[i]) % 3; }
    for (let i = 0; i < 12; i++) { nep[i] = ep[m.ep[i]]; neo[i] = (eo[m.ep[i]] + m.eo[i]) % 2; }
    this.cp = ncp; this.co = nco; this.ep = nep; this.eo = neo;
    return this;
  }
  // Move number m: face * 3 + power (0 quarter, 1 half, 2 counter-quarter).
  turn(m) {
    const f = (m / 3) | 0;
    const times = (m % 3) + 1;
    for (let k = 0; k < times; k++) this.quarter(f);
    return this;
  }
  isSolved() {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  toFacelets() {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }
  static fromFacelets(s) {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    const seenE = new Set();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]];
      const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j;
      c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}

// ------------------------------------------------------------------ coordinates
//
// A permutation coordinate tracks some cubies (start..end) among all slots.
// Its value is (combination rank) * (permutations) + (permutation rank): the
// combination rank is the subset of slots they sit in, written in the
// binomial number system, and the permutation rank is the Lehmer code of
// their order. get/set are exact inverses.

function makePermCoord(isCorner, start, end) {
  const n = isCorner ? 8 : 12;
  const k = end - start + 1;
  const maxB = FACT[k];
  const size = cnk(n, k) * maxB;
  function get(perm) {
    const slots = [];
    const vals = [];
    for (let j = 0; j < n; j++) {
      const v = perm[j];
      if (v >= start && v <= end) { slots.push(j); vals.push(v); }
    }
    let a = 0;
    for (let i = 0; i < k; i++) a += cnk(slots[i], i + 1);
    let b = 0;
    for (let i = 0; i < k; i++) {
      let c = 0;
      for (let j = i + 1; j < k; j++) if (vals[j] < vals[i]) c++;
      b += c * FACT[k - 1 - i];
    }
    return a * maxB + b;
  }
  function set(perm, idx) {
    let b = idx % maxB;
    let a = (idx / maxB) | 0;
    const slots = new Array(k);
    for (let j = k; j >= 1; j--) {
      let s = j - 1;
      while (cnk(s + 1, j) <= a) s++;
      slots[j - 1] = s;
      a -= cnk(s, j);
    }
    const avail = [];
    for (let v = start; v <= end; v++) avail.push(v);
    const vals = new Array(k);
    for (let i = 0; i < k; i++) {
      const f = FACT[k - 1 - i];
      const d = (b / f) | 0;
      b %= f;
      vals[i] = avail.splice(d, 1)[0];
    }
    for (let i = 0; i < n; i++) perm[i] = -1;
    for (let i = 0; i < k; i++) perm[slots[i]] = vals[i];
    return perm;
  }
  return { size, get, set };
}

const COORD = {
  flip: {
    get: (eo) => { let v = 0; for (let i = 0; i <= 10; i++) v = 2 * v + eo[i]; return v; },
    set: (eo, v) => {
      let s = 0;
      for (let i = 10; i >= 0; i--) { eo[i] = v % 2; s += eo[i]; v = (v / 2) | 0; }
      eo[11] = s % 2;
      return eo;
    },
  },
  twist: {
    get: (co) => { let v = 0; for (let i = 0; i <= 6; i++) v = 3 * v + co[i]; return v; },
    set: (co, v) => {
      let s = 0;
      for (let i = 6; i >= 0; i--) { co[i] = v % 3; s += co[i]; v = (v / 3) | 0; }
      co[7] = (3 - (s % 3)) % 3;
      return co;
    },
  },
  FRtoBR: makePermCoord(false, 8, 11),
  URFtoDLF: makePermCoord(true, 0, 5),
  URtoDF: makePermCoord(false, 0, 5),
  URtoUL: makePermCoord(false, 0, 2),
  UBtoDF: makePermCoord(false, 3, 5),
};

const cornerParity = (cp) => {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cp[j] > cp[i]) s++;
  return s % 2;
};

// ------------------------------------------------------------------ tables

const N_FLIP = 2048, N_TWIST = 2187, N_FR = 11880, N_SLICE = 495, N_SLICEPERM = 24;
const N_URF = 20160, N_URDF = 20160, N_URUL = 1320, N_UBDF = 1320;

// Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2.
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IS_P2 = new Uint8Array(18);
for (const m of MOVES2) IS_P2[m] = 1;
// A quarter turn flips corner parity; a half turn does not.
const PARITY_MOVE = [new Uint8Array(18), new Uint8Array(18)];
for (let m = 0; m < 18; m++) {
  const flip = (m % 3 === 1) ? 0 : 1;
  PARITY_MOVE[0][m] = flip;
  PARITY_MOVE[1][m] = 1 - flip;
}

// Moves allowed after a move on face f: never the same face twice running,
// and opposite faces only in the order U D, R L, F B (so U D and D U are not
// both tried — the two orders reach the same cube).
function buildNext(moves) {
  return Array.from({ length: 7 }, (_, last) => {
    const out = [];
    for (const m of moves) {
      const f = (m / 3) | 0;
      if (last === 6 || (f !== last && f !== last - 3)) out.push(m);
    }
    return Int8Array.from(out);
  });
}
const NEXT1 = buildNext(Array.from({ length: 18 }, (_, m) => m));
const NEXT2 = buildNext(MOVES2);

const T = {};

function buildMoveTable(coord, size, apply) {
  const table = new Int32Array(size * 18);
  const cube = new Cube();
  for (let i = 0; i < size; i++) {
    apply(cube, i);
    for (let f = 0; f < 6; f++) {
      for (let p = 0; p < 3; p++) {
        cube.quarter(f);
        table[i * 18 + f * 3 + p] = coord.get(cube);
      }
      cube.quarter(f); // fourth turn restores the cube
    }
  }
  return table;
}

function buildTables() {
  if (T.ready) return;
  // Move tables: what each coordinate becomes under each of the 18 moves.
  T.flip = buildMoveTable(
    { get: (c) => COORD.flip.get(c.eo) },
    N_FLIP,
    (c, i) => { COORD.flip.set(c.eo, i); },
  );
  T.twist = buildMoveTable(
    { get: (c) => COORD.twist.get(c.co) },
    N_TWIST,
    (c, i) => { COORD.twist.set(c.co, i); },
  );
  T.fr = buildMoveTable(
    { get: (c) => COORD.FRtoBR.get(c.ep) },
    N_FR,
    (c, i) => { COORD.FRtoBR.set(c.ep, i); },
  );
  T.urf = buildMoveTable(
    { get: (c) => COORD.URFtoDLF.get(c.cp) },
    N_URF,
    (c, i) => { COORD.URFtoDLF.set(c.cp, i); },
  );
  T.urdf = buildMoveTable(
    { get: (c) => COORD.URtoDF.get(c.ep) },
    N_URDF,
    (c, i) => { COORD.URtoDF.set(c.ep, i); },
  );
  T.urul = buildMoveTable(
    { get: (c) => COORD.URtoUL.get(c.ep) },
    N_URUL,
    (c, i) => { COORD.URtoUL.set(c.ep, i); },
  );
  T.ubdf = buildMoveTable(
    { get: (c) => COORD.UBtoDF.get(c.ep) },
    N_UBDF,
    (c, i) => { COORD.UBtoDF.set(c.ep, i); },
  );
  // The middle slice's permutation (0..23) under each move, read off the
  // FRtoBR table at the coordinate where the slice edges sit in the slice
  // (combination rank 494) with that permutation.
  T.slicePerm = new Int32Array(N_SLICEPERM * 18);
  for (let s = 0; s < N_SLICEPERM; s++) {
    for (let m = 0; m < 18; m++) {
      T.slicePerm[s * 18 + m] = T.fr[(494 * 24 + s) * 18 + m] % 24;
    }
  }
  // Merge: the up/down edge permutation from its two halves. Only the
  // 336 x 336 block a phase-2 state can sit in is ever read.
  T.merge = new Int32Array(336 * 336);
  const a = new Cube();
  const b = new Cube();
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      COORD.URtoUL.set(a.ep, x);
      COORD.UBtoDF.set(b.ep, y);
      let bad = false;
      for (let i = 0; i < 8; i++) {
        if (a.ep[i] !== -1) {
          if (b.ep[i] !== -1) { bad = true; break; }
          b.ep[i] = a.ep[i];
        }
      }
      T.merge[x * 336 + y] = bad ? -1 : COORD.URtoDF.get(b.ep);
    }
  }
  // Pruning tables by breadth-first search from the solved state. A queue
  // (not a level scan) keeps this to one pass over every state. The solved
  // state of the phase-1 tables is (flip 0, slice 494): the four slice edges
  // sit in the last four slots, and that subset's combination rank is
  // C(8,1)+C(9,2)+C(10,3)+C(11,4) = 494, not 0. Starting the search at 0
  // would measure distance to a state that is not the solved cube.
  const SOLVED_SLICE = N_SLICE - 1;
  const bfs = (size, moves, next, start = 0) => {
    const dist = new Uint8Array(size).fill(255);
    dist[start] = 0;
    const queue = new Int32Array(size);
    let head = 0, tail = 0;
    queue[tail++] = start;
    while (head < tail) {
      const s = queue[head++];
      const d = dist[s] + 1;
      for (const m of moves) {
        const t = next(s, m);
        if (dist[t] === 255) { dist[t] = d; queue[tail++] = t; }
      }
    }
    return dist;
  };
  const ALL = Array.from({ length: 18 }, (_, m) => m);
  T.sliceFlip = bfs(N_SLICE * N_FLIP, ALL, (i, m) => {
    const slice = i % N_SLICE;
    const flip = (i / N_SLICE) | 0;
    return T.flip[flip * 18 + m] * N_SLICE + ((T.fr[slice * 24 * 18 + m] / 24) | 0);
  }, SOLVED_SLICE);
  T.sliceTwist = bfs(N_SLICE * N_TWIST, ALL, (i, m) => {
    const slice = i % N_SLICE;
    const twist = (i / N_SLICE) | 0;
    return T.twist[twist * 18 + m] * N_SLICE + ((T.fr[slice * 24 * 18 + m] / 24) | 0);
  }, SOLVED_SLICE);
  T.sliceUrdfParity = bfs(N_SLICEPERM * N_URDF * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICEPERM;
    const c = (i / 2 / N_SLICEPERM) | 0;
    return (T.urdf[c * 18 + m] * N_SLICEPERM + T.slicePerm[slice * 18 + m]) * 2 + PARITY_MOVE[parity][m];
  });
  T.sliceUrfParity = bfs(N_SLICEPERM * N_URF * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % N_SLICEPERM;
    const c = (i / 2 / N_SLICEPERM) | 0;
    return (T.urf[c * 18 + m] * N_SLICEPERM + T.slicePerm[slice * 18 + m]) * 2 + PARITY_MOVE[parity][m];
  });
  T.ready = true;
}

// ------------------------------------------------------------------ search

const MAXLEN = 22; // never return a solution longer than this
const NODES_PER_CUBE = 40000000; // fixed work budget per cube (deterministic)
const path = new Int8Array(64);
let spent = 0;
let stop = false;
let best = null;
let bestLen = MAXLEN + 1;
// Initial coordinates of the cube being solved (for the phase-1 replay).
let I_URF = 0, I_FR = 0, I_PARITY = 0, I_URUL = 0, I_UBDF = 0;

const dist1 = (flip, twist, slice) =>
  Math.max(T.sliceFlip[N_SLICE * flip + slice], T.sliceTwist[N_SLICE * twist + slice]);
const dist2 = (urdf, urf, slicePerm, parity) =>
  Math.max(
    T.sliceUrdfParity[(N_SLICEPERM * urdf + slicePerm) * 2 + parity],
    T.sliceUrfParity[(N_SLICEPERM * urf + slicePerm) * 2 + parity],
  );

function phase2(depth, togo, urdf, urf, slicePerm, parity, last) {
  if (++spent > NODES_PER_CUBE) { stop = true; return false; }
  if (togo === 0) return dist2(urdf, urf, slicePerm, parity) === 0;
  if (dist2(urdf, urf, slicePerm, parity) > togo) return false;
  const next = NEXT2[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    if (phase2(depth + 1, togo - 1,
      T.urdf[urdf * 18 + m], T.urf[urf * 18 + m], T.slicePerm[slicePerm * 18 + m],
      PARITY_MOVE[parity][m], (m / 3) | 0)) return true;
    if (stop) return false;
  }
  return false;
}

function startPhase2(d1) {
  let urf = I_URF, fr = I_FR, parity = I_PARITY, urul = I_URUL, ubdf = I_UBDF;
  for (let i = 0; i < d1; i++) {
    const m = path[i];
    urf = T.urf[urf * 18 + m];
    fr = T.fr[fr * 18 + m];
    parity = PARITY_MOVE[parity][m];
    urul = T.urul[urul * 18 + m];
    ubdf = T.ubdf[ubdf * 18 + m];
  }
  const urdf = T.merge[urul * 336 + ubdf];
  if (urdf < 0) return;
  const slicePerm = fr % N_SLICEPERM;
  const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
  const d2min = dist2(urdf, urf, slicePerm, parity);
  for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
    if (phase2(d1, d2, urdf, urf, slicePerm, parity, last)) {
      best = Array.from(path.subarray(0, d1 + d2));
      bestLen = d1 + d2;
      // 14 or fewer always scores the full 1,000 (par is never below 14),
      // so there is nothing left to gain on this cube.
      if (bestLen <= 14) stop = true;
      return;
    }
    if (stop) return;
  }
}

function phase1(depth, togo, flip, twist, slice, last) {
  if (++spent > NODES_PER_CUBE) { stop = true; return; }
  if (togo === 0) {
    if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IS_P2[path[depth - 1]])) startPhase2(depth);
    return;
  }
  if (dist1(flip, twist, slice) > togo) return;
  const next = NEXT1[last];
  for (let k = 0; k < next.length; k++) {
    const m = next[k];
    path[depth] = m;
    phase1(depth + 1, togo - 1,
      T.flip[flip * 18 + m], T.twist[twist * 18 + m],
      (T.fr[slice * 24 * 18 + m] / 24) | 0, (m / 3) | 0);
    if (stop) return;
  }
}

function solveCube(cube) {
  const flip0 = COORD.flip.get(cube.eo);
  const twist0 = COORD.twist.get(cube.co);
  const fr0 = COORD.FRtoBR.get(cube.ep);
  I_URF = COORD.URFtoDLF.get(cube.cp);
  I_FR = fr0;
  I_PARITY = cornerParity(cube.cp);
  I_URUL = COORD.URtoUL.get(cube.ep);
  I_UBDF = COORD.UBtoDF.get(cube.ep);
  best = null;
  bestLen = MAXLEN + 1;
  spent = 0;
  stop = false;
  for (let d1 = 0; d1 < bestLen && !stop; d1++) {
    phase1(0, d1, flip0, twist0, (fr0 / 24) | 0, 6);
  }
  return best;
}

// ------------------------------------------------------------------ driver

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
buildTables();
for (const id of readdirSync(I).sort()) {
  const cube = Cube.fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  const moves = solveCube(cube);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
}
