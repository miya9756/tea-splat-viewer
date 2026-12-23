// Every sample of three TEA-written .tgs files, decoded here and compared with TEA's own decoder (tests/fixtures,
// written by tools/make_fixtures.py): block fields and static rows bit for bit, the appearance within a float32
// rounding. Then refusals: a changed byte, a truncated file, a malformed index.
//
//   node --test tests/*.test.mjs
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createHash } from 'node:crypto';

import { parseIndex, blockFields } from '../src/tgs.js';
import { decodeTile, evalAll, evalFrame, evalRows, fieldTiles } from '../src/tea.js';
import { decodeAttributes, decodeStatic } from '../src/reference.js';

const FIXTURES = new URL('./fixtures/', import.meta.url);

function open(name) {
  const buf = new Uint8Array(fs.readFileSync(new URL(name + '.tgs', FIXTURES)));
  assert.equal(new TextDecoder().decode(buf.subarray(0, 8)), 'TGSQ0001');
  const length = new DataView(buf.buffer, buf.byteOffset).getUint32(12, true);
  const start = 16 + length;
  const { index, parts } = parseIndex(new TextDecoder().decode(buf.subarray(16, start)), buf.length - start);
  const part = (id) => {
    const p = parts.get(id);
    const bytes = buf.subarray(start + p.offset, start + p.offset + p.length);
    assert.equal(sha(bytes), p.sha256, `part ${id}`);
    return bytes;
  };
  const expected = JSON.parse(fs.readFileSync(new URL(name + '.json', FIXTURES), 'utf8'));
  return { buf, index, part, expected };
}

function sha(bytes) {
  return createHash('sha256').update(bytes).digest('hex');
}

function floats(array) {
  return new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
}

function blockField({ index, part }, block, name) {
  const M = index.rows - index.static_rows, T = block.stop - block.start;
  const out = new Float32Array(M * T * 3);
  let row = 0;
  for (const tile of fieldTiles(part(block[name]), name, block.start, block.stop, M, index.epsilon[name])) {
    out.set(evalAll(decodeTile(tile.bytes, tile.count, T, index.epsilon[name])), row * T * 3);
    row += tile.count;
  }
  assert.equal(row, M);
  return out;
}

function close(got, want, label) {
  assert.equal(got.length, want.length, label);
  for (let i = 0; i < got.length; i++) {
    const d = Math.abs(got[i] - want[i]);
    if (d > 1e-6 * Math.max(1, Math.abs(want[i]))) assert.fail(`${label}[${i}]: ${got[i]} != ${want[i]}`);
  }
}

for (const name of ['plain', 'scale', 'dc']) {
  test(`${name}: every moving sample matches TEA bit for bit`, () => {
    const f = open(name);
    assert.deepEqual(blockFields(f.index), f.expected.fields);
    assert.equal(f.index.blocks.length, f.expected.blocks.length);
    f.index.blocks.forEach((block, b) => {
      for (const field of blockFields(f.index)) {
        assert.equal(sha(floats(blockField(f, block, field))), f.expected.blocks[b][field], `block ${b} ${field}`);
      }
    });
  });

  test(`${name}: one frame on demand equals the same frame of the whole block`, () => {
    const f = open(name);
    const block = f.index.blocks[f.index.blocks.length - 1], T = block.stop - block.start;
    const M = f.index.rows - f.index.static_rows, eps = f.index.epsilon.position, t = T - 1;
    const whole = blockField(f, block, 'position');
    const frame = new Float32Array(M * 3);
    let row = 0;
    for (const tile of fieldTiles(f.part(block.position), 'position', block.start, block.stop, M, eps)) {
      evalFrame(decodeTile(tile.bytes, tile.count, T, eps), t, frame, row * 3);
      row += tile.count;
    }
    for (let i = 0; i < M; i++) {
      for (let e = 0; e < 3; e++) assert.equal(frame[3 * i + e], whole[(i * T + t) * 3 + e]);
    }
  });

  test(`${name}: some rows of every frame equal the same rows of the whole frame`, () => {
    const f = open(name);
    let corrected = 0;
    for (const block of f.index.blocks) {
      const T = block.stop - block.start, M = f.index.rows - f.index.static_rows;
      for (const field of blockFields(f.index)) {
        const eps = f.index.epsilon[field];
        for (const tile of fieldTiles(f.part(block[field]), field, block.start, block.stop, M, eps)) {
          const model = decodeTile(tile.bytes, tile.count, T, eps);
          corrected += model.cRow ? model.cRow.length : 0;
          const rows = Int32Array.from({ length: tile.count }, (_, i) => i).filter((i) => i % 3 === 1 || i === tile.count - 1);
          const whole = new Float32Array(tile.count * 3), some = new Float32Array(rows.length * 3 + 6);
          for (let t = 0; t < T; t++) {
            evalFrame(model, t, whole, 0);
            evalRows(model, t, rows, some, 2);
            rows.forEach((i, j) => { for (let e = 0; e < 3; e++) assert.equal(some[3 * (j + 2) + e], whole[3 * i + e]); });
          }
        }
      }
    }
    assert.ok(corrected > 0, 'the fixture has corrected samples');
  });

  test(`${name}: static rows and appearance match TEA`, () => {
    const f = open(name), { index, expected } = f;
    const st = decodeStatic(f.part(index.reference.static), index.static_rows);
    assert.deepEqual(Object.keys(st), Object.keys(expected.static));
    for (const key of Object.keys(st)) assert.equal(sha(floats(st[key])), expected.static[key], `static ${key}`);
    const a = decodeAttributes(f.part(index.reference.attributes), index.rows);
    const want = expected.attributes;
    if (want.log_scale === null) assert.equal(a.logScale, null);
    else close(a.logScale, want.log_scale, 'log_scale');
    if (want.dc === null) assert.equal(a.dc, null);
    else close(a.dc, want.dc, 'dc');
    close(a.opacity, want.opacity, 'opacity');
    const rest = new Float32Array(index.rows * a.coefficients);
    for (let i = 0; i < index.rows; i++) rest.set(a.palette.subarray(a.shLabel[i] * a.coefficients, (a.shLabel[i] + 1) * a.coefficients), i * a.coefficients);
    close(rest, want.rest, 'rest');
  });
}

test('a changed byte in a block field is refused', () => {
  const f = open('plain');
  const block = f.index.blocks[0];
  const bytes = f.part(block.position).slice();
  bytes[bytes.length >> 1] ^= 0x40;
  const M = f.index.rows - f.index.static_rows;
  assert.throws(() => {
    for (const tile of fieldTiles(bytes, 'position', block.start, block.stop, M, f.index.epsilon.position)) {
      decodeTile(tile.bytes, tile.count, block.stop - block.start, f.index.epsilon.position);
    }
  });
});

test('a truncated file and a malformed index are refused', () => {
  const f = open('plain');
  const length = new DataView(f.buf.buffer, f.buf.byteOffset).getUint32(12, true);
  const text = new TextDecoder().decode(f.buf.subarray(16, 16 + length));
  const data = f.buf.length - 16 - length;
  assert.throws(() => parseIndex(text, data - 1), /cover the file/);
  const index = JSON.parse(text);
  index.blocks[0].start = 1;
  assert.throws(() => parseIndex(JSON.stringify(index), data), /blocks/);
  const other = JSON.parse(text);
  other.epsilon.color = 0.1;
  assert.throws(() => parseIndex(JSON.stringify(other), data), /fields/);
});
