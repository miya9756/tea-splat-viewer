// TEA sparse tile archives (base-sparse-v1) in the .tgs subset, decoded bit for bit as TEA's Python decoder does.
//
// A tile codes rows x frames x 3 float32 samples. It is either raw float32 samples or a linear integer basis (rank
// curves and one integer weight per row and curve, the weights stored as they are or against the mean of the four
// nearest earlier rows) plus sparse integer corrections of step 2 eps / sqrt(3) * 0.999. Decoding a tile here builds a
// TileModel once; evalFrame then forms any one frame of it, so a player never holds a whole decoded block.
//
//   const tile = decodeTile(bytes, rows, frames, epsilon);
//   evalFrame(tile, t, out, offset)    // writes rows x 3 float32 at out[offset * 3 ...]
//   evalAll(tile)                      // Float32Array [rows, frames, 3], for tests
//
// Every sample equals float32((sum_r W[i, r] * A[r, t, e]) * scale + centre[t, e] + k * step), the sum exact in
// float64 because every product and partial sum is an integer of magnitude at most 2^53 (checked).
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { parsePacket, byteplanes, fail } from './packet.js';

const BLOCK = 4096;          // values per bit-plane block (temporal_layout._BITPLANE_BLOCK_VALUES)
const PLANES = 32;           // int32 words
const LEADING = 3;           // columns stored as they are, in which the nearest earlier rows are found
const NEAREST = 4;
const MAX_BITS = 20;
const MAX_WEIGHT = 2 ** 24;
const MAX_CORRECTION = 2 ** 20;
const STEP_FRACTION = 0.999;
const LINEAR = ['basis16', 'basis32', 'basis64', 'basis'];
const STORAGES = {
  'curve-major-zigzag-bitplanes': 'rows',
  'four-nearest-earlier-rows-in-three-leading-columns-mean-residual-curve-major-zigzag-bitplanes': 'nearest',
};

export function correctionStep(epsilon) { return 2 * epsilon / Math.sqrt(3) * STEP_FRACTION; }

// int32 zigzag words in bit planes: blocks of 4096 values, 32 planes of ceil(m / 8) bytes each, little bit order.
function unbitplanes(s, count) {
  let at = 0;
  const out = new Float64Array(count);
  for (let first = 0; first < count; first += BLOCK) {
    const len = Math.min(BLOCK, count - first), pb = (len + 7) >> 3, rem = len & 7;
    if (rem) for (let b = 0; b < PLANES; b++) if (s[at + b * pb + pb - 1] >> rem) fail('bit-plane padding is not zero');
    const words = new Int32Array(len);
    for (let b = 0; b < PLANES; b++) {
      const row = at + b * pb;
      for (let v = 0; v < len; v++) words[v] |= ((s[row + (v >> 3)] >> (v & 7)) & 1) << b;
    }
    for (let v = 0; v < len; v++) { const w = words[v]; out[first + v] = (w >>> 1) ^ -(w & 1); }
    at += PLANES * pb;
  }
  if (at !== s.length) fail('bit-plane length mismatch');
  return out;
}

// Each row r >= 1 adds floor((2 S + c) / (2 c)) to its columns >= 3, S the sum over its c nearest earlier rows in
// (exact squared distance over columns 0-2, then index); rows before the fifth use every earlier row. Neighbours are
// found through a k-d tree over the distinct points whose nodes know their earliest row, so only earlier rows are
// candidates (row_prediction.nearest_earlier and restore give the same values).
function restoreNearest(W, rows, rank) {
  if (rows < 2) return;
  const ids = new Map(), px = [], py = [], pz = [], rowsOf = [];
  for (let r = 0; r < rows; r++) {
    const a = W[r * rank], b = W[r * rank + 1], c = W[r * rank + 2];
    const key = a + ',' + b + ',' + c;
    let p = ids.get(key);
    if (p === undefined) { p = px.length; ids.set(key, p); px.push(a); py.push(b); pz.push(c); rowsOf.push([]); }
    rowsOf[p].push(r);
  }
  const P = px.length, X = Float64Array.from(px), Y = Float64Array.from(py), Z = Float64Array.from(pz);
  const first = new Int32Array(P);
  for (let p = 0; p < P; p++) first[p] = rowsOf[p][0];
  const LEAF = 8, perm = new Int32Array(P);
  for (let p = 0; p < P; p++) perm[p] = p;
  const cap = 4 * Math.ceil(P / LEAF) + 4;
  const nLo = new Int32Array(cap), nHi = new Int32Array(cap), nL = new Int32Array(cap).fill(-1), nR = new Int32Array(cap).fill(-1);
  const bx0 = new Float64Array(cap), bx1 = new Float64Array(cap), by0 = new Float64Array(cap), by1 = new Float64Array(cap);
  const bz0 = new Float64Array(cap), bz1 = new Float64Array(cap), nFirst = new Int32Array(cap);
  const coord = [X, Y, Z];
  let nodes = 0;
  const build = (lo, hi) => {
    const id = nodes++;
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity, z0 = Infinity, z1 = -Infinity, f = 2147483647;
    for (let i = lo; i < hi; i++) {
      const p = perm[i];
      if (X[p] < x0) x0 = X[p]; if (X[p] > x1) x1 = X[p]; if (Y[p] < y0) y0 = Y[p]; if (Y[p] > y1) y1 = Y[p];
      if (Z[p] < z0) z0 = Z[p]; if (Z[p] > z1) z1 = Z[p]; if (first[p] < f) f = first[p];
    }
    nLo[id] = lo; nHi[id] = hi; bx0[id] = x0; bx1[id] = x1; by0[id] = y0; by1[id] = y1; bz0[id] = z0; bz1[id] = z1;
    nFirst[id] = f;
    if (hi - lo > LEAF) {
      const ex = x1 - x0, ey = y1 - y0, ez = z1 - z0, C = coord[ex >= ey && ex >= ez ? 0 : (ey >= ez ? 1 : 2)];
      const sub = Array.from(perm.subarray(lo, hi)).sort((u, v) => C[u] - C[v]);
      perm.set(sub, lo);
      const mid = (lo + hi) >> 1;
      nL[id] = build(lo, mid); nR[id] = build(mid, hi);
    }
    return id;
  };
  build(0, P);
  const box = (id, a, b, c) => {
    const dx = a < bx0[id] ? bx0[id] - a : (a > bx1[id] ? a - bx1[id] : 0);
    const dy = b < by0[id] ? by0[id] - b : (b > by1[id] ? b - by1[id] : 0);
    const dz = c < bz0[id] ? bz0[id] - c : (c > bz1[id] ? c - bz1[id] : 0);
    return dx * dx + dy * dy + dz * dz;
  };
  const bd = new Float64Array(NEAREST), bj = new Int32Array(NEAREST), stack = new Int32Array(cap);
  for (let r = 1; r < rows; r++) {
    const ar = W[r * rank], br = W[r * rank + 1], cr = W[r * rank + 2], want = Math.min(NEAREST, r);
    let m = 0, sp = 0;
    stack[sp++] = 0;
    while (sp) {
      const id = stack[--sp];
      if (nFirst[id] >= r) continue;
      if (m === want && box(id, ar, br, cr) > bd[want - 1]) continue;   // an equal distance may still win on index
      if (nL[id] < 0) {
        for (let i = nLo[id]; i < nHi[id]; i++) {
          const p = perm[i];
          if (first[p] >= r) continue;
          const ex = ar - X[p], ey = br - Y[p], ez = cr - Z[p], d = ex * ex + ey * ey + ez * ez;
          const L = rowsOf[p];
          for (let q = 0; q < L.length; q++) {
            const j = L[q];
            if (j >= r) break;
            if (m < want || d < bd[want - 1] || (d === bd[want - 1] && j < bj[want - 1])) {
              let s = m < want ? m++ : want - 1;
              while (s > 0 && (bd[s - 1] > d || (bd[s - 1] === d && bj[s - 1] > j))) { bd[s] = bd[s - 1]; bj[s] = bj[s - 1]; s--; }
              bd[s] = d; bj[s] = j;
            } else break;
          }
        }
      } else {
        const l = nL[id], rr = nR[id];
        if (box(l, ar, br, cr) <= box(rr, ar, br, cr)) { stack[sp++] = rr; stack[sp++] = l; }
        else { stack[sp++] = l; stack[sp++] = rr; }
      }
    }
    for (let c = LEADING; c < rank; c++) {
      let sum = 0;
      for (let q = 0; q < m; q++) sum += W[bj[q] * rank + c];
      W[r * rank + c] += Math.floor((2 * sum + m) / (2 * m));
    }
  }
}

function corrections(bytes, samples) {
  const { metadata: m, arrays } = parsePacket(bytes, { maxBytes: samples * 32 + 4096 });
  if (m.kind !== 'sparse-corrections' || m.samples !== samples || !Number.isInteger(m.count)) {
    fail('malformed sparse corrections');
  }
  const count = m.count;
  for (const name of ['cells', 'kx', 'ky', 'kz']) if (!arrays[name] || arrays[name].shape[1] !== count) fail('malformed sparse corrections');
  const steps = byteplanes(arrays.cells), kx = byteplanes(arrays.kx), ky = byteplanes(arrays.ky), kz = byteplanes(arrays.kz);
  const cells = new Float64Array(count);
  let c = 0;
  for (let q = 0; q < count; q++) {
    if ((q === 0 && steps[q] < 0) || (q > 0 && steps[q] <= 0)) fail('corrected cells do not ascend');
    c += steps[q]; cells[q] = c;
    if (Math.abs(kx[q]) > MAX_CORRECTION || Math.abs(ky[q]) > MAX_CORRECTION || Math.abs(kz[q]) > MAX_CORRECTION) fail('a correction exceeds its bound');
    if (kx[q] === 0 && ky[q] === 0 && kz[q] === 0) fail('a corrected cell has no correction');
  }
  if (count && cells[count - 1] >= samples) fail('a corrected cell lies outside its tile');
  return { cells, kx, ky, kz, count };
}

// One tile archive -> a TileModel.
export function decodeTile(bytes, rows, frames, epsilon) {
  const outer = parsePacket(bytes);
  const m = outer.metadata;
  if (m.kind !== 'base-sparse-v1') fail(`a tile of kind ${m.kind}; .tgs admits base-sparse-v1`);
  if (m.shape[0] !== rows || m.shape[1] !== frames || m.shape[2] !== 3 || m.epsilon !== epsilon) fail('a tile of another shape or bound');
  if (m.order !== 'given' || m.triangles !== null || m.dtype !== '<f4') fail('a tile outside the .tgs subset');
  const g = m.groups;
  if (g.length !== 1 || g[0].start !== 0 || g[0].stop !== frames || g[0].rows !== rows || g[0].route_start !== 0) fail('a tile of several groups');
  const step = m.step;
  if (step !== correctionStep(epsilon)) fail('a tile correction step differs');
  if (g[0].storage === 'raw') {
    const raw = outer.arrays.g0000_raw;
    if (!raw || raw.dtype !== '<f4' || raw.data.length !== rows * frames * 3) fail('a malformed raw tile');
    corrections(outer.arrays.corrections.data, 0);
    return { rows, frames, storage: 'raw', raw: raw.data };
  }
  if (!LINEAR.includes(m.base)) fail(`base ${m.base}; .tgs admits the linear integer basis`);
  const model = parsePacket(outer.arrays.g0000_model.data);
  const mm = model.metadata;
  const storage = STORAGES[mm.weight_storage];
  if (mm.kind !== 'integer-basis-model' || !storage) fail('a model outside the .tgs subset');
  const rank = mm.rank, cstep = mm.coefficient_step;
  if (!Number.isInteger(rank) || rank < 1 || (storage === 'nearest' && rank <= LEADING)) fail('a malformed model rank');
  const bits = model.arrays.bits.data, centre32 = model.arrays.centre.data;
  if (bits.length !== rank || centre32.length !== frames * 3) fail('malformed model arrays');
  // curves: [rank, frames, 3] differences along time
  const d = unbitplanes(model.arrays.curves.data, rank * frames * 3);
  let top = 0;
  for (let r = 0; r < rank; r++) { if (bits[r] > MAX_BITS) fail('curve precision too large'); if (bits[r] > top) top = bits[r]; }
  const Ct = new Float64Array(frames * rank * 3);      // [frames][rank][3], aligned to the finest precision
  let peakA = 0;
  for (let r = 0; r < rank; r++) {
    const limit = 2 ** bits[r], shift = 2 ** (top - bits[r]);
    for (let e = 0; e < 3; e++) {
      let acc = 0;
      for (let t = 0; t < frames; t++) {
        acc += d[(r * frames + t) * 3 + e];
        if (Math.abs(acc) > limit) fail('a curve exceeds its precision');
        const v = acc * shift;
        Ct[(t * rank + r) * 3 + e] = v;
        if (Math.abs(v) > peakA) peakA = Math.abs(v);
      }
    }
  }
  const wv = unbitplanes(model.arrays.weights.data, rank * rows);   // curve-major [rank, rows]
  const W = new Float64Array(rows * rank);
  for (let r = 0; r < rank; r++) for (let i = 0; i < rows; i++) W[i * rank + r] = wv[r * rows + i];
  if (storage === 'nearest') restoreNearest(W, rows, rank);
  let peakW = 0;
  for (let i = 0; i < W.length; i++) { const a = Math.abs(W[i]); if (a > peakW) peakW = a; }
  if (peakW > MAX_WEIGHT) fail('a weight exceeds its bound');
  if (rank * peakW * peakA > 2 ** 53) fail('a base whose products exceed 2^53');
  const centre = Float64Array.from(centre32);
  const c = corrections(outer.arrays.corrections.data, rows * frames);
  // corrections bucketed by frame, rows ascending within a frame
  const framePtr = new Int32Array(frames + 1);
  for (let q = 0; q < c.count; q++) framePtr[(c.cells[q] % frames) + 1]++;
  for (let t = 0; t < frames; t++) framePtr[t + 1] += framePtr[t];
  const fill = framePtr.slice(0, frames), cRow = new Int32Array(c.count), cK = new Float64Array(c.count * 3);
  for (let q = 0; q < c.count; q++) {
    const t = c.cells[q] % frames, at = fill[t]++;
    cRow[at] = Math.floor(c.cells[q] / frames);
    cK[3 * at] = c.kx[q]; cK[3 * at + 1] = c.ky[q]; cK[3 * at + 2] = c.kz[q];
  }
  return { rows, frames, storage, rank, W, Ct, centre, scale: cstep * 2 ** -top, step, framePtr, cRow, cK };
}

// Frame t of a tile: rows x 3 float32 into out, starting at row ``offset``.
export function evalFrame(tile, t, out, offset = 0) {
  const { rows, frames } = tile;
  let o = offset * 3;
  if (tile.storage === 'raw') {
    const raw = tile.raw;
    for (let i = 0; i < rows; i++, o += 3) {
      const s = (i * frames + t) * 3;
      out[o] = raw[s]; out[o + 1] = raw[s + 1]; out[o + 2] = raw[s + 2];
    }
    return;
  }
  const { rank, W, Ct, centre, scale, step, framePtr, cRow, cK } = tile;
  const base = t * rank * 3, c0 = centre[3 * t], c1 = centre[3 * t + 1], c2 = centre[3 * t + 2];
  let q = framePtr[t];
  const qEnd = framePtr[t + 1];
  let next = q < qEnd ? cRow[q] : -1;
  for (let i = 0, wi = 0; i < rows; i++, o += 3, wi += rank) {
    let a0 = 0, a1 = 0, a2 = 0;
    for (let r = 0, cb = base; r < rank; r++, cb += 3) {
      const w = W[wi + r];
      a0 += w * Ct[cb]; a1 += w * Ct[cb + 1]; a2 += w * Ct[cb + 2];
    }
    const v0 = a0 * scale + c0, v1 = a1 * scale + c1, v2 = a2 * scale + c2;
    if (i === next) {
      out[o] = v0 + cK[3 * q] * step; out[o + 1] = v1 + cK[3 * q + 1] * step; out[o + 2] = v2 + cK[3 * q + 2] * step;
      q++;
      next = q < qEnd ? cRow[q] : -1;
    } else { out[o] = v0; out[o + 1] = v1; out[o + 2] = v2; }
  }
}

// Frame t of some rows of a tile (``rows``: ascending row indices inside the tile), rows.length x 3 float32 into out
// from row ``offset``, each sample the same float32 as evalFrame forms.
export function evalRows(tile, t, rows, out, offset = 0) {
  const { frames } = tile;
  let o = offset * 3;
  if (tile.storage === 'raw') {
    const raw = tile.raw;
    for (let j = 0; j < rows.length; j++, o += 3) {
      const s = (rows[j] * frames + t) * 3;
      out[o] = raw[s]; out[o + 1] = raw[s + 1]; out[o + 2] = raw[s + 2];
    }
    return;
  }
  const { rank, W, Ct, centre, scale, step, framePtr, cRow, cK } = tile;
  const base = t * rank * 3, c0 = centre[3 * t], c1 = centre[3 * t + 1], c2 = centre[3 * t + 2];
  let q = framePtr[t];
  const qEnd = framePtr[t + 1];
  for (let j = 0; j < rows.length; j++, o += 3) {
    const i = rows[j], wi = i * rank;
    let a0 = 0, a1 = 0, a2 = 0;
    for (let r = 0, cb = base; r < rank; r++, cb += 3) {
      const w = W[wi + r];
      a0 += w * Ct[cb]; a1 += w * Ct[cb + 1]; a2 += w * Ct[cb + 2];
    }
    const v0 = a0 * scale + c0, v1 = a1 * scale + c1, v2 = a2 * scale + c2;
    while (q < qEnd && cRow[q] < i) q++;
    if (q < qEnd && cRow[q] === i) {
      out[o] = v0 + cK[3 * q] * step; out[o + 1] = v1 + cK[3 * q + 1] * step; out[o + 2] = v2 + cK[3 * q + 2] * step;
    } else { out[o] = v0; out[o + 1] = v1; out[o + 2] = v2; }
  }
}

export function evalAll(tile) {
  const { rows, frames } = tile, out = new Float32Array(rows * frames * 3), frame = new Float32Array(rows * 3);
  for (let t = 0; t < frames; t++) {
    evalFrame(tile, t, frame, 0);
    for (let i = 0; i < rows; i++) {
      const o = (i * frames + t) * 3;
      out[o] = frame[3 * i]; out[o + 1] = frame[3 * i + 1]; out[o + 2] = frame[3 * i + 2];
    }
  }
  return out;
}

// A .tgs block field packet: its tiles' archives and row counts.
export function fieldTiles(bytes, field, start, stop, rows, epsilon) {
  const { metadata: m, arrays } = parsePacket(bytes);
  if (m.kind !== 'tgs-block-field' || m.field !== field || m.start !== start || m.stop !== stop || m.epsilon !== epsilon) {
    fail(`block field ${field} [${start}, ${stop}) does not match its index`);
  }
  if (m.shape[0] !== rows || m.shape[1] !== stop - start) fail('block field shape mismatch');
  const counts = m.tiles;
  if (counts.reduce((a, b) => a + b, 0) !== rows) fail('block field tiles do not cover its rows');
  return counts.map((count, i) => ({ count, bytes: arrays['tile' + String(i).padStart(4, '0')].data }));
}
