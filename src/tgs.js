// The .tgs container: prefix, JSON index, parts fetched one at a time (HTTP range requests) and checked by SHA-256.
//
//   const file = await TgsFile.open(url);          // reads the prefix and the index only
//   const bytes = await file.part(name);           // one part, its checksum verified
//
// A server that ignores range requests sends the whole file once; it is then kept and sliced.
//
// Copyright 2026 The TEA splat viewer authors. Licensed under the Apache License, Version 2.0.

import { fail } from './packet.js';

const MAGIC = 'TGSQ0001';
const VERSION = 1;
const KEYS = ['format', 'version', 'kind', 'rows', 'static_rows', 'frames', 'times', 'fps', 'sh_degree', 'epsilon',
  'static_rule', 'bounds', 'camera', 'reference', 'blocks', 'parts'];

function hex(buffer) {
  return Array.from(new Uint8Array(buffer), (b) => b.toString(16).padStart(2, '0')).join('');
}

// The block fields of a file: position and rotvec, then scale when the file codes Gaussians that change size and dc
// (the SH DC, r g b) when it codes Gaussians whose base colour changes.
const FIELDS = ['position', 'rotvec', 'scale', 'dc'];
export function blockFields(index) {
  const names = Object.keys(index.epsilon);
  if (!names.includes('position') || !names.includes('rotvec') || names.some((n) => !FIELDS.includes(n))) {
    fail('unsupported .tgs fields');
  }
  return FIELDS.filter((n) => names.includes(n));
}

export function parseIndex(text, dataBytes) {
  const index = JSON.parse(text);
  if (JSON.stringify(Object.keys(index)) !== JSON.stringify(KEYS)) fail('not a .tgs index');
  if (index.format !== 'tgs' || index.version !== VERSION || index.kind !== 'gaussian-sequence-tgs-v1') fail('unsupported .tgs index');
  const parts = new Map();
  let offset = 0;
  for (const p of index.parts) {
    if (p.offset !== offset || !(p.length > 0) || typeof p.sha256 !== 'string' || p.sha256.length !== 64) fail('malformed .tgs part table');
    parts.set(p.name, p);
    offset += p.length;
  }
  if (dataBytes !== undefined && offset !== dataBytes) fail('the .tgs parts do not cover the file');
  if (index.times.length !== index.frames) fail('the .tgs clock does not match its frames');
  const fields = blockFields(index);
  let at = 0;
  for (const b of index.blocks) {
    if (b.start !== at || !(b.stop > b.start) || fields.some((name) => !parts.has(b[name]))) fail('malformed .tgs blocks');
    at = b.stop;
  }
  if (index.blocks.length && at !== index.frames) fail('the .tgs blocks do not cover every frame');
  return { index, parts };
}

export class TgsFile {
  constructor(url, index, parts, dataStart, whole) {
    this.url = url; this.index = index; this.parts = parts; this.dataStart = dataStart; this.whole = whole;
    this.bytesFetched = 0;
  }

  static async open(url, { signal } = {}) {
    let res = await fetch(url, { headers: { Range: 'bytes=0-65535' }, signal });
    if (!res.ok) fail(`cannot load ${url}: HTTP ${res.status}`);
    let head = new Uint8Array(await res.arrayBuffer());
    let whole = res.status === 200 ? head : null;
    const total = TgsFile.totalSize(res, whole);
    for (let i = 0; i < 8; i++) if (head[i] !== MAGIC.charCodeAt(i)) fail('not a .tgs file');
    const view = new DataView(head.buffer, head.byteOffset);
    if (view.getUint32(8, true) !== VERSION) fail('unsupported .tgs version');
    const length = view.getUint32(12, true), dataStart = 16 + length;
    if (head.length < dataStart) {
      res = await fetch(url, { headers: { Range: `bytes=0-${dataStart - 1}` }, signal });
      head = new Uint8Array(await res.arrayBuffer());
      if (res.status === 200) whole = head;
    }
    const text = new TextDecoder().decode(head.subarray(16, dataStart));
    const { index, parts } = parseIndex(text, total === undefined ? undefined : total - dataStart);
    const file = new TgsFile(url, index, parts, dataStart, whole);
    file.bytesFetched = head.length;
    return file;
  }

  static totalSize(res, whole) {
    if (whole) return whole.length;
    const range = res.headers.get('Content-Range');
    const m = range && /\/(\d+)$/.exec(range);
    return m ? Number(m[1]) : undefined;
  }

  async part(name, { signal, verify = true } = {}) {
    const p = this.parts.get(name);
    if (!p) fail('no .tgs part ' + name);
    const first = this.dataStart + p.offset, last = first + p.length - 1;
    let bytes;
    if (this.whole) bytes = this.whole.subarray(first, last + 1);
    else {
      let res;
      for (let attempt = 0; ; attempt++) {
        try {
          res = await fetch(this.url, { headers: { Range: `bytes=${first}-${last}` }, signal });
          if (res.ok) break;
          throw new Error('HTTP ' + res.status);
        } catch (error) {
          if (signal?.aborted || attempt >= 3) throw error;
          await new Promise((r) => setTimeout(r, 400 * (attempt + 1)));
        }
      }
      const got = new Uint8Array(await res.arrayBuffer());
      if (res.status === 200) { this.whole = got; bytes = got.subarray(first, last + 1); }
      else bytes = got;
      this.bytesFetched += got.length;
    }
    if (bytes.length !== p.length) fail('truncated .tgs part ' + name);
    if (verify && globalThis.crypto?.subtle) {
      const digest = hex(await crypto.subtle.digest('SHA-256', bytes));
      if (digest !== p.sha256) fail('the .tgs part ' + name + ' fails its checksum');
    }
    return bytes;
  }
}
