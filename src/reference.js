// The reference of a .tgs file: appearance of every row and the frame-0 state of the static rows.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { parsePacket, byteplanes, fail } from './packet.js';

const SH_CODE = 127;

// -> {logScale [3N] | null (a file with a scale field), dc [3N] | null (a file with a dc field), opacity [N], shDegree,
//     shLabel Uint16Array [N] | null,
//     palette Float32Array [K * C] | null, coefficients C, entries K}
export function decodeAttributes(bytes, rows) {
  const { metadata: m, arrays: a } = parsePacket(bytes);
  if (m.kind !== 'tgs-reference-attributes' || m.rows !== rows) fail('not the appearance of these rows');
  const book = (codes, values) => {
    const out = new Float32Array(rows * 3), c = codes.data;
    for (let i = 0; i < rows; i++) for (let e = 0; e < 3; e++) out[3 * i + e] = values.data[c[e * rows + i]];
    return out;
  };
  const logScale = a.scale ? book(a.scale, a.scale_book) : null, dc = a.dc ? book(a.dc, a.dc_book) : null;
  const opacity = new Float32Array(rows);
  for (let i = 0; i < rows; i++) opacity[i] = a.opacity.data[i] / 255;
  const out = { logScale, dc, opacity, shDegree: m.sh_degree, shLabel: null, palette: null, coefficients: 0, entries: 0 };
  if (m.sh_degree) {
    const [K, C] = a.sh_palette.shape, codes = a.sh_palette.data, scale = a.sh_scale.data;
    const palette = new Float32Array(K * C);
    for (let k = 0; k < K; k++) for (let c = 0; c < C; c++) palette[k * C + c] = codes[k * C + c] * (scale[c] / SH_CODE);
    const lo = a.sh_label.data, label = new Uint16Array(rows);
    for (let i = 0; i < rows; i++) label[i] = lo[i] | (lo[rows + i] << 8);
    Object.assign(out, { shLabel: label, palette, coefficients: C, entries: K });
  }
  return out;
}

// -> {position Float32Array [3S], rotvec Float32Array [3S], scale Float32Array [3S] (a file with a scale field),
//     dc Float32Array [3S] (a file with a dc field)}
export function decodeStatic(bytes, rows) {
  const { metadata: m, arrays: a } = parsePacket(bytes);
  if (m.kind !== 'tgs-static-rows' || m.rows !== rows) fail('not the static part of these rows');
  const field = (grid, names) => {
    const out = new Float32Array(rows * 3);
    names.forEach((name, e) => {
      const d = byteplanes(a[name]);
      let q = 0;
      for (let i = 0; i < rows; i++) { q += d[i]; out[3 * i + e] = grid.origin[e] + q * grid.step; }
    });
    return out;
  };
  const out = { position: field(m.position, ['px', 'py', 'pz']), rotvec: field(m.rotvec, ['rx', 'ry', 'rz']) };
  if (m.scale) out.scale = field(m.scale, ['sx', 'sy', 'sz']);
  if (m.dc) out.dc = field(m.dc, ['cr', 'cg', 'cb']);
  return out;
}

// Rotation vectors -> unit quaternions (w, x, y, z), float32 [4n].
export function rotvecToQuat(v, out = new Float32Array((v.length / 3) * 4), outOffset = 0, n = v.length / 3) {
  for (let i = 0; i < n; i++) {
    const x = v[3 * i], y = v[3 * i + 1], z = v[3 * i + 2];
    const a = Math.sqrt(x * x + y * y + z * z);
    const s = a < 1e-4 ? 0.5 - (a * a) / 48 : Math.sin(a / 2) / a;
    const o = (outOffset + i) * 4;
    out[o] = Math.cos(a / 2); out[o + 1] = x * s; out[o + 2] = y * s; out[o + 3] = z * s;
  }
  return out;
}
