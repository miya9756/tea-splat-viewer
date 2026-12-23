// Trajectories: the sample of rows, the history filled from frames and blocks, the span drawn, the blocks still
// missing, the rows left out for hardly moving, and the vertices of a long trail. Then the track worker's decode: the
// sampled rows of a fixture's blocks equal the same rows of the whole block field.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';

import { chooseTracks, TrackHistory, trailVertices } from '../src/tracks.js';
import { parseIndex } from '../src/tgs.js';
import { decodeTile, evalAll, evalRows, fieldTiles } from '../src/tea.js';

test('the sample is evenly spaced among opaque moving rows, ascending', () => {
  const S = 3, M = 10, opacity = new Float32Array(S + M).fill(0.9);
  opacity[S + 2] = 0.1; opacity[S + 7] = 0.0;
  const rows = chooseTracks(opacity, S, M, 4);
  assert.equal(rows.length, 4);
  for (const r of rows) assert.ok(r !== 2 && r !== 7 && r >= 0 && r < M);
  for (let k = 1; k < rows.length; k++) assert.ok(rows[k] > rows[k - 1]);
  assert.equal(chooseTracks(opacity, S, M, 100).length, 9);     // all but the transparent one, when too few are opaque
});

test('history: frames from playback and blocks, the span, the missing blocks', () => {
  const blocks = [{ start: 0, stop: 4 }, { start: 4, stop: 8 }, { start: 8, stop: 10 }];
  const h = new TrackHistory(Int32Array.from([1, 3]), 10, blocks);
  const frame = (f) => Float32Array.from({ length: 5 * 3 }, (_, i) => f * 100 + i);
  assert.equal(h.span(6, 5), null);
  h.recordFrame(6, frame(6));
  h.recordFrame(5, frame(5));
  assert.deepEqual(Array.from(h.data.subarray(6 * 6, 7 * 6)), [603, 604, 605, 609, 610, 611]);
  assert.deepEqual(h.span(6, 5), [5, 6]);
  assert.deepEqual(h.missing(6, 5), [1, 0]);           // frames 2..6: block 1 lacks 4, block 0 lacks 2 and 3
  const block0 = new Float32Array(4 * 2 * 3).fill(7);
  h.fillFrames(0, 4, block0);
  assert.deepEqual(h.missing(6, 5), [1]);
  h.recordFrame(4, frame(4));
  assert.deepEqual(h.missing(6, 5), []);
  assert.deepEqual(h.span(6, 5), [2, 6]);
  assert.deepEqual(h.span(6, 100), [0, 6]);           // no wrap past frame 0
  assert.equal(h.filled, 7);
  assert.deepEqual(h.takeDirty(), [[6, 7], [5, 6], [0, 4], [4, 5]]);
  assert.deepEqual(h.takeDirty(), []);
});

test('history: rows that hardly move over the span are left out', () => {
  const blocks = [{ start: 0, stop: 2 }, { start: 2, stop: 4 }];
  const h = new TrackHistory(Int32Array.from([0, 1]), 4, blocks);
  // row 0 still, row 1 moves by 3 along x in the second block
  for (let f = 0; f < 4; f++) h.recordFrame(f, Float32Array.from([1, 1, 1, f < 2 ? 0 : 3 * (f - 2), 0, 0]));
  assert.deepEqual(Array.from(h.visible(0, 1, 0.5)), []);
  assert.deepEqual(Array.from(h.visible(0, 3, 0.5)), [1]);
  assert.deepEqual(Array.from(h.visible(2, 3, 3.5)), []);
  assert.deepEqual(Array.from(h.visible(0, 3, 0)), [0, 1]);
});

test('a trail is drawn every stride-th frame, anchored to the stride, ending at t', () => {
  const frames = (a, t, max) => {
    const { stride, c, count } = trailVertices(a, t, max);
    return Array.from({ length: count }, (_, k) => (k === 0 ? a : k === count - 1 ? t : c + (k - 1) * stride));
  };
  assert.deepEqual(frames(3, 7, 160), [3, 4, 5, 6, 7]);
  assert.deepEqual(frames(0, 10, 6), [0, 3, 6, 9, 10]);
  assert.deepEqual(frames(1, 11, 6), [1, 3, 6, 9, 11]);
  assert.deepEqual(frames(2, 12, 6), [2, 3, 6, 9, 12]);
  for (const [a, t] of [[0, 1733], [17, 1699], [5, 6]]) {
    const f = frames(a, t, 160);
    assert.ok(f.length <= 161 && f[0] === a && f[f.length - 1] === t);
    for (let k = 1; k < f.length; k++) assert.ok(f[k] >= f[k - 1]);
  }
});

test('the sampled rows of every block equal the same rows of the whole block field', () => {
  for (const name of ['plain', 'scale', 'dc']) {
    const buf = new Uint8Array(fs.readFileSync(new URL(`./fixtures/${name}.tgs`, import.meta.url)));
    const length = new DataView(buf.buffer, buf.byteOffset).getUint32(12, true), start = 16 + length;
    const { index, parts } = parseIndex(new TextDecoder().decode(buf.subarray(16, start)), buf.length - start);
    const part = (id) => { const p = parts.get(id); return buf.subarray(start + p.offset, start + p.offset + p.length); };
    const M = index.rows - index.static_rows, eps = index.epsilon.position;
    const rows = chooseTracks(new Float32Array(index.rows).fill(1), index.static_rows, M, Math.ceil(M / 7));
    for (const block of index.blocks) {
      const T = block.stop - block.start, K = rows.length;
      // as track_worker.js does it
      const data = new Float32Array(T * K * 3);
      let first = 0, j = 0;
      const whole = new Float32Array(M * T * 3);
      for (const tile of fieldTiles(part(block.position), 'position', block.start, block.stop, M, eps)) {
        const model = decodeTile(tile.bytes, tile.count, T, eps);
        whole.set(evalAll(model), first * T * 3);
        const end = first + tile.count;
        let k = j;
        while (k < K && rows[k] < end) k++;
        const local = rows.subarray(j, k).map((r) => r - first);
        for (let t = 0; t < T; t++) evalRows(model, t, local, data.subarray((t * K + j) * 3, (t * K + k) * 3), 0);
        first = end; j = k;
      }
      for (let t = 0; t < T; t++) for (let k = 0; k < K; k++) for (let e = 0; e < 3; e++) {
        assert.equal(data[(t * K + k) * 3 + e], whole[(rows[k] * T + t) * 3 + e]);
      }
    }
  }
});
